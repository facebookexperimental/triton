"""Target-only correctness checks for fresh grouped metadata and SGLang capture."""

import argparse
import json
import os
from pathlib import Path

import torch

from bench_grouped_gemm import validate
from gemm_shapes import SHAPES
from grouped_gemm_plans import PLANS
from sglang_tlx_linear import grouped_linear_2d, select_plan, try_linear


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True)
    p.add_argument("--mode", choices=("metadata_smoke", "tlx_256", "tlx_hybrid"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if Path("/home/sujasper/triton-optimization/fb-triton").exists():
        raise RuntimeError("GPU execution belongs on an authorized target")
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    assert bdf == os.environ["BENCHMARK_EXPECTED_BDF"]
    if args.mode == "metadata_smoke":
        shape = (129, 257, 256)
        launch_plan = PLANS["small_128x256"]
    else:
        s = next(s for s in SHAPES if s.name == args.case and s.flydsl_selected)
        shape = (s.m, s.n, s.k)
        launch_plan = select_plan(shape, args.mode)
    m, n, k = shape
    torch.manual_seed(42)
    # Offset views exercise real matrix pointers without changing canonical pitches.
    a = torch.randn((m * k + 8,), device="cuda", dtype=torch.bfloat16)[8:].view(m, k)
    weight = torch.randn((n * k + 8,), device="cuda", dtype=torch.bfloat16)[8:].view(n, k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "metadata_smoke":
        launch = lambda: grouped_linear_2d(a, weight, launch_plan)
    else:
        from sglang.multimodal_gen.runtime.layers import linear

        assert linear._FLUX2_TLX_GEMM_MODE == args.mode and linear.USE_AITER_GFX1250
        launch = lambda: linear.apply_unquantized_linear(a.view(1, m, k), weight).view(m, n)
    out = launch()
    torch.cuda.synchronize()
    eager_metrics = validate(torch, a, weight, out)
    saved = out.clone()
    newer = launch()
    torch.cuda.synchronize()
    assert newer.data_ptr() != out.data_ptr()
    torch.testing.assert_close(out, saved, atol=0, rtol=0)
    validate(torch, a, weight, newer)
    # Fresh metadata/output allocations must work inside graph capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = launch()
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    graph_metrics = validate(torch, a, weight, captured)
    # Replay must read updated operands, rather than a frozen host pointer/data copy.
    a.mul_(0.5)
    weight.mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    updated_metrics = validate(torch, a, weight, captured)
    compiled_metrics = None
    if args.mode != "metadata_smoke":
        compiled = torch.compile(linear.apply_unquantized_linear, fullgraph=True, mode="reduce-overhead")
        for _ in range(3):
            result = compiled(a.view(1, m, k), weight).view(m, n)
            torch.cuda.synchronize()
            compiled_metrics = validate(torch, a, weight, result)
        # Check dispatch refusal without accidentally invoking untested GEMMs.
        assert try_linear(a[:1], weight, None, args.mode) is None
    record = dict(status="eager, fresh-output, graph and updated-input correctness passed",
                  case=args.case, shape=shape, plan=launch_plan.name, mode=args.mode,
                  bdf=bdf, compute_units=props.multi_processor_count,
                  eager=eager_metrics, graph=graph_metrics, updated_inputs=updated_metrics,
                  compiled=compiled_metrics, timing_collected=False)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(args.output, record["status"], flush=True)


if __name__ == "__main__":
    main()
