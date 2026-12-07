# Muse Spark Open plain decode on AMD MI350X

The Muse Spark Open layer was designed and implemented in TLX. One persistent
launch per rank runs the full MXFP4 decoder layer on eight xGMI-connected MI350X
GPUs. The example uses one new token per request and supports batches of 1, 2,
4 and 8 requests with full or sliding-window attention and FP8 KV in 16-token
pages.

## Run

From the Triton checkout with ROCm PyTorch and fbtriton installed, set GPU
visibility to the eight GPUs on one xGMI fabric.

```sh
torchrun --standalone --nproc-per-node=8 -m \
  third_party.tlx.tutorials.amd_muse_spark_decode.benchmark --mode correctness
torchrun --standalone --nproc-per-node=8 -m \
  third_party.tlx.tutorials.amd_muse_spark_decode.benchmark --mode benchmark
python -m pytest third_party/tlx/tutorials/testing/test_amd_muse_spark_decode.py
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
- `packing.py` packs logical layer weights. `runtime.py` binds the
  plain-decode specialization and launches it against the peer scratch.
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
