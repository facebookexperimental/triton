# Full-shape measurement status

Only stable-host, correctness-gated benchmark records supply timings. AITER entries for fallback shapes are direct diagnostics.

| Shape | M×N×K | Grouped | AITER | F.linear proxy |
|---|---|---|---|---|
| single_input | 4112×55296×6144 | 1155.01 µs / 2419.0 TFLOP/s (6 processes) | 1192.82 µs / 2342.4 TFLOP/s (6 processes) | — |
| single_output | 4112×6144×24576 | 523.60 µs / 2371.6 TFLOP/s (6 processes) | 537.92 µs / 2308.5 TFLOP/s (6 processes) | — |
| image_ff_input | 3600×36864×6144 | 684.56 µs / 2382.2 TFLOP/s (6 processes) | 704.91 µs / 2313.4 TFLOP/s (6 processes) | — |
| image_ff_output | 3600×6144×18432 | 367.15 µs / 2220.8 TFLOP/s (6 processes) | 371.47 µs / 2195.0 TFLOP/s (6 processes) | — |
| image_qkvo | 3600×6144×6144 | 127.25 µs / 2136.0 TFLOP/s (6 processes) | 128.49 µs / 2115.3 TFLOP/s (6 processes) | — |
| text_ff_input | 512×36864×6144 | 125.81 µs / 1843.4 TFLOP/s (6 processes) | 127.45 µs / 1819.8 TFLOP/s (6 processes) | — |
| text_ff_output | 512×6144×18432 | 161.30 µs / 719.0 TFLOP/s (6 processes) | 133.76 µs / 866.9 TFLOP/s (6 processes) | — |
| text_qkvo | 512×6144×6144 | 53.90 µs / 717.1 TFLOP/s (6 processes) | 33.34 µs / 1159.3 TFLOP/s (6 processes) | — |
| context_embed | 512×6144×15360 | 135.17 µs / 714.9 TFLOP/s (6 processes) | 109.95 µs / 879.0 TFLOP/s (6 processes) | — |
| image_embed | 3600×6144×128 | unsupported | correctness passed; stable timing pending | correctness passed; stable timing pending |
| final_projection | 3600×128×6144 | 50.28 µs / 112.6 TFLOP/s (6 processes) | 31.29 µs / 181.0 TFLOP/s (6 processes) | — |
| time_guidance_input | 1×6144×256 | 5.34 µs / 0.6 TFLOP/s (6 processes) | 4.11 µs / 0.8 TFLOP/s (6 processes) | correctness passed; stable timing pending |
| time_guidance_output | 1×6144×6144 | 49.61 µs / 1.5 TFLOP/s (6 processes) | 29.72 µs / 2.5 TFLOP/s (6 processes) | correctness passed; stable timing pending |
| double_modulation | 1×36864×6144 | 61.75 µs / 7.3 TFLOP/s (6 processes) | 53.70 µs / 8.4 TFLOP/s (6 processes) | correctness passed; stable timing pending |
| single_modulation | 1×18432×6144 | 57.36 µs / 3.9 TFLOP/s (6 processes) | 48.84 µs / 4.6 TFLOP/s (6 processes) | correctness passed; stable timing pending |
| final_modulation | 1×12288×6144 | 52.53 µs / 2.9 TFLOP/s (6 processes) | 37.44 µs / 4.0 TFLOP/s (6 processes) | correctness passed; stable timing pending |
