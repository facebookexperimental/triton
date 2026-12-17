# Vendored: the hand-scheduled asm kernel

`gen_fa5.py` generates `fa5_full.s`, a hand-scheduled gfx1250 assembly kernel (`fa_fwd`) for the same launch as
TLX's `full_kernel`: head-128 paged prefill attention, 16 query / 2 KV heads, page 64, shuffled BF16 KV cache,
256-row (32 tokens x 8 heads) query blocks, fixed-reference-maximum softmax with an exact rerun for overflowing rows.
It was written at Meta to replace the serving stack's Triton launch and is bit-identical to it.

| file | origin | change |
|---|---|---|
| `gen_fa5.py` | the generator of the measured build | docstring line 2: the model name replaced by "head-128" (no effect on the output) |
| `build_opts.txt` | the measured build's generator options | none |
| `build_asm.sh` | new | generate, assemble with ROCm's `amdclang++` / `ld.lld`, check the sha256 |

`build_asm.sh` reproduces the measured code object byte for byte
(sha256 `6c4b8d30f12f6bf89c5f21f88ccb0bfa8d5c91f20fb4aa43c30660e3f9392129`, assembled with ROCm 10.3's LLVM).

The kernel: 4 waves (one per SIMD), 64 query rows per wave, 1024 VGPRs, 288 KB LDS (an 8-slot TDM ring of K and V
tiles), the hot loop unrolled over 8 key tiles. Kernel arguments (88 bytes): `q, k_cache, v_cache, out, cu_q,
seq_lens, block_table` (pointers), then `block_table_stride, num_seqs, num_q_blocks, q_block_offset,
seq_lens_is_int64, q_bytes, block_table_bytes, num_pages` (int32). Grid: `2 * num_q_blocks` workgroups of 128
threads. All global accesses go through buffer descriptors sized by the byte counts (out-of-range reads return 0,
writes are dropped).
