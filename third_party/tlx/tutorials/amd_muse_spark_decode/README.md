# Muse Spark Open plain decode on AMD MI350X

The Muse Spark Open layer was designed and implemented in TLX. One persistent
launch per rank runs the full MXFP4 decoder layer on eight xGMI-connected MI350X
GPUs. It runs decode steps of 1, 2, 4, 8 and 16 requests and DFlash2 verify
steps of one or two requests with 8 draft tokens each, with full or
sliding-window (2047) attention and FP8 E4M3 KV in 16-token pages. The kernels
are the ones served from sgl-amd-mono commit b1ac0c9; two-request verify
admission follows sgl-amd-mono 791c216.

## Run

From the Triton checkout with ROCm PyTorch and fbtriton installed, set GPU
visibility to the eight GPUs on one xGMI fabric.

```sh
torchrun --standalone --nproc-per-node=8 -m \
  third_party.tlx.tutorials.amd_muse_spark_decode.benchmark --mode correctness
torchrun --standalone --nproc-per-node=8 -m \
  third_party.tlx.tutorials.amd_muse_spark_decode.benchmark --mode benchmark
python -m pytest third_party/tlx/tutorials/testing/test_amd_muse_spark_decode.py \
  third_party/tlx/tutorials/testing/test_amd_muse_spark_serving.py \
  third_party/tlx/tutorials/testing/test_amd_muse_spark_sglang_adapter.py
```

The launcher generates one layer of logical weights and paged inputs. Each
rank packs its own MXFP4 expert shards and BF16 projection tensors. The
staged PyTorch reference reads the logical tensors and uses RCCL to gather
and sum TP shards. The test checks attention and KV writes from the original
inputs, then supplies the kernel's observed intermediate values to the
reference for routing, experts, and the final residual and normalization.
This isolates errors at each stage from upstream rounding across MXFP4
quantization boundaries. It also reports end-to-end output error and checks
graph replay with a new mailbox generation and changed inputs. The command
reports every cell after a numerical failure. Use `--diagnostics-dir` to save
output, intermediate, and reference tensors.

## Code map

- `kernels/muse_spark/layer.py` defines the launch and its static work plan.
  Nearby modules implement projections, attention and the MoE stages.
- `kernels/mailbox.py` defines the tagged mailbox protocol for the device
  hand-offs. `peer.py` allocates uncached scratch and exchanges HIP IPC
  handles between ranks.
- `serving.py` is the framework-neutral serving API: `pack_layer` packs one
  rank's slice of a checkpoint layer, `build_experts` builds the MXFP4 expert
  slices, and `Runner` precompiles the variants and makes graph-capturable
  launches.
- `packing.py` packs the tutorial's logical layer weights. `runtime.py` binds
  the plain-decode specialization and launches it through `serving.py`.
- `sglang_adapter.py` is a reference SGLang integration. The tutorial does not
  import it.
- `reference.py` implements the staged equations used by the checks and the
  benchmark.

The benchmark reports the median, p10 and p90 of max-rank microseconds per
layer and can save the samples with `--samples-csv`. It interleaves graph
replay of the fused layer and eager execution of the staged reference.
The staged path materializes dequantized tensors for the experts it uses and
incurs PyTorch dispatch overhead, so the comparison measures the complete
implementations. Fixture construction, initial compilation and mailbox
setup are outside the measured interval. Use `--widths`, `--layer` and
`--contexts` to restrict the sweep.

The layer and expert layout incorporate MIT-licensed TokenSpeed code. See
`kernels/LICENSE-tokenspeed` and the notices in the files.

## Use from SGLang

`serving.py` ships with fbtriton as
`triton.language.extra.tlx.tutorials.amd_muse_spark_decode.serving`. The adapter
below targets `zztbit/sglang` at `0e47a121dd31488d362bec8eb73fe8125ae48d22`
on `muse-fbtriton-tlx`.

1. Copy `sglang_adapter.py` to
   `python/sglang/srt/rocm_muse_spark/tlx_monokernel.py` in SGLang's
   `muse-fbtriton-tlx` branch. Add `tlx_monokernel` alongside `tlx_ops` in the
   `sglang.srt.rocm_muse_spark` imports in `model.py`.
2. Make the three `rocm_muse_spark/model.py` edits listed in its docstring:
   keep the stored experts while the switch is on, call
   `tlx_monokernel.attach(self)` at the end of `load_weights`, and route
   eligible layers in `MuseSpark1xModel.forward` through `launch`.
3. Install fbtriton built from this checkout in the SGLang environment. Verify
   the import from outside the checkout, then launch with
   `SGLANG_TLX_MONOKERNEL=1`.

```sh
python -c 'from triton.language.extra.tlx.tutorials.amd_muse_spark_decode.serving import Runner'
```

```sh
SGLANG_TLX_MONOKERNEL=1 python -m sglang.launch_server \
  --model-path amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --tp-size 8 --ep-size 8 --attention-backend aiter \
  --page-size 16 --kv-cache-dtype fp8_e4m3
```

The kernels run layers 1-60 of decode steps of up to 16 requests and of DFlash2
verify steps of one or two requests. Layers 0 and 61 (BF16 experts), prefill and
mixed batches, larger batches, and other KV formats run SGLang's own code. The
adapter keeps SGLang's stored experts until its first eligible step has checked
the KV pool and free memory on every rank; if a check fails it stays off.
Leave SGLang's fused FFN boundaries enabled (`MUSE_FUSE_FFN_BOUNDARY=1`, the
default).
For DFlash2, add `--speculative-algorithm DFLASH`,
`--speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2`, and
`--speculative-num-draft-tokens 8` to the same command. The verify launch uses
AITER's unified page tables.
