# Grouped BF16 versus AITER: supported-shape pairwise comparison

Six AB/BA pairs per shape; correctness and stable-GPU pre/posthealth required. Speedup is median(AITER/grouped) within matched process pairs. Values above1 favor grouped. Partial results remain provisional.

Invocation counts are per DiT forward and per 50-step image generation, assuming one forward per step and no additional CFG forward. Rows are ranked by calls × measured AITER latency, with M1 diagnostics listed separately.

| Projection | M×N×K | Calls/DiT | Calls/50-step run | AITER time/DiT ms | TLX µs / TFLOP/s | AITER µs / TFLOP/s | TLX speedup | Pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| single_input | 4112×55296×6144 | 48 | 2400 | 57.255 | 1155.01 / 2419.0 | 1192.82 / 2342.4 | 1.033× | 6/6 |
| single_output | 4112×6144×24576 | 48 | 2400 | 25.820 | 523.60 / 2371.6 | 537.92 / 2308.5 | 1.029× | 6/6 |
| image_ff_input | 3600×36864×6144 | 8 | 400 | 5.639 | 684.56 / 2382.2 | 704.91 / 2313.4 | 1.028× | 6/6 |
| image_qkvo | 3600×6144×6144 | 32 | 1600 | 4.112 | 127.25 / 2136.0 | 128.49 / 2115.3 | 1.010× | 6/6 |
| image_ff_output | 3600×6144×18432 | 8 | 400 | 2.972 | 367.15 / 2220.8 | 371.47 / 2195.0 | 1.013× | 6/6 |
| text_ff_output | 512×6144×18432 | 8 | 400 | 1.070 | 161.30 / 719.0 | 133.76 / 866.9 | 0.830× | 6/6 |
| text_qkvo | 512×6144×6144 | 32 | 1600 | 1.067 | 53.90 / 717.1 | 33.34 / 1159.3 | 0.619× | 6/6 |
| text_ff_input | 512×36864×6144 | 8 | 400 | 1.020 | 125.81 / 1843.4 | 127.45 / 1819.8 | 1.014× | 6/6 |
| context_embed | 512×6144×15360 | 1 | 50 | 0.110 | 135.17 / 714.9 | 109.95 / 879.0 | 0.812× | 6/6 |
| final_projection | 3600×128×6144 | 1 | 50 | 0.031 | 50.28 / 112.6 | 31.29 / 181.0 | 0.622× | 6/6 |
| double_modulation (direct diagnostic) | 1×36864×6144 | 2 | 100 | 0.107 | 61.75 / 7.3 | 53.70 / 8.4 | 0.868× | 6/6 |
| time_guidance_output (direct diagnostic) | 1×6144×6144 | 2 | 100 | 0.059 | 49.61 / 1.5 | 29.72 / 2.5 | 0.599× | 6/6 |
| single_modulation (direct diagnostic) | 1×18432×6144 | 1 | 50 | 0.049 | 57.36 / 3.9 | 48.84 / 4.6 | 0.851× | 6/6 |
| final_modulation (direct diagnostic) | 1×12288×6144 | 1 | 50 | 0.037 | 52.53 / 2.9 | 37.44 / 4.0 | 0.713× | 6/6 |
| time_guidance_input (direct diagnostic) | 1×6144×256 | 2 | 100 | 0.008 | 5.34 / 0.6 | 4.11 / 0.8 | 0.768× | 6/6 |

Ten production-eligible shapes, weighted by calls: grouped 97.27 ms; AITER 99.10 ms. This is an isolated hot-kernel sum.

Image embedding3600×6144×128 is unsupported by the grouped depth-2 schedule and excluded. M1 conditioning results do not compare against SGLang's fused fallback.
