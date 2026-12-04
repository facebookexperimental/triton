# Group-size-one grouped GEMM results

Measured on the stable256-CU MI450, physical GPU0 0001:01:00.0. Exact input4112×55296×6144 and output4112×6144×24576. Group count1, cluster size1, no padding/repacking. FP32 accumulation and native16-bit output.

| Kernel | Dtype | Input µs | Input PFLOP/s | Output µs | Output PFLOP/s |
|---|---|---:|---:|---:|---:|
| grouped | fp16 | 1199.96 | 2.328 | 543.58 | 2.284 |
| grouped | bf16 | 1153.65 | 2.422 | 521.58 | 2.381 |
| aiter | bf16 | 1190.03 | 2.348 | 540.03 | 2.299 |
| tlx | bf16 | 1780.37 | 1.569 | 770.73 | 1.611 |

BF16 grouped is a private datatype-only specialization of the FP16 reference. It writes BF16 directly; there is no additional output-conversion kernel. The unmodified FP16 reference is measured separately.

All six smoke/full-shape correctness processes and all24 timing processes passed validation and posthealth. Checks include NaN initialization, three synchronized eager calls with full GPU FP32/CPU FP64 reference checks, and graph output equality before/after timing. Metadata and output allocation are excluded from hot-graph timing.

BF16 input: 35.20% lower latency than current TLX and 3.06% lower than AITER in this screen.
BF16 output: 32.33% lower latency than current TLX and 3.42% lower than AITER in this screen.

These are separate-process measurements with fixed provider order per pass, not an interleaved paired comparison. The large gap versus current TLX is clear; the small AITER margin should be confirmed with interleaved/order-balanced timing. ATT and rotating-weight validation remain before any optimization promotion. No end-to-end FLUX latency is claimed.

Grouped source:2b6413c49ccfea09fd87c0eec8636f0fd7eb9c00. Compiler:c3d9acacf154a962410450c95059053eba385a6c, native4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d. Torch2.12.0+rocm10.1.0, HIP7.16.26385. AITERda5345189b300210f24b5668e4abdbacf2009946, FlyDSL0.5.3. Source, dtype diff, commands, raw samples and health records: data/flux2-gfx1250/grouped-gemm/r0.
