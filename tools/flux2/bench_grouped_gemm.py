#!/usr/bin/env python3
"""Group-size-one gfx1250 reference, with separate FP16/BF16 results."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

from grouped_gemm_plans import PLANS, runtime_kernel


def load_reference(path, dtype):
    name = "triton.tlx.ops.kernels.grouped_gemm.flux2_reference_" + dtype
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate(torch, a, weight, out):
    reference = a.float() @ weight.T.float()
    error = out.float() - reference
    rms = error.square().mean().sqrt().item() / max(reference.square().mean().sqrt().item(), 1e-30)
    peak = error.abs().max().item() / max(reference.abs().max().item(), 1e-30)
    limits = (0.001, 0.003) if a.dtype == torch.float16 else (0.008, 0.02)
    if not torch.isfinite(out).all().item() or rms > limits[0] or peak > limits[1]:
        raise RuntimeError(f"Correctness failed: nrmse={rms}, scaled_peak={peak}")
    rows = [0, a.shape[0] // 2, a.shape[0] - 1]
    cols = [0, weight.shape[0] // 2, weight.shape[0] - 1]
    expected64 = a[rows].double().cpu() @ weight[cols].double().cpu().T
    torch.testing.assert_close(reference[rows][:, cols].double().cpu(), expected64, atol=.02, rtol=1e-4)
    return dict(status="passed", nrmse=rms, scaled_peak=peak, full_fp32_reference=True, cpu_fp64_spots=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], required=True)
    parser.add_argument("--provider", choices=["grouped", "aiter", "torch-fallback"], default="grouped")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--shape", choices=["smoke", "smoke_short", "smoke_long", "input", "output"])
    selection.add_argument("--case", help="Named projection from the source-derived FLUX.2 inventory")
    parser.add_argument("--mode", choices=["compile", "correctness", "graph-check", "benchmark", "capture"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--programs", type=int, default=256)
    parser.add_argument("--plan", choices=PLANS, default="baseline_256")
    parser.add_argument("--capture-dispatch", type=int, default=7,
                        help="Warmed matching dispatch for ATT; does not affect benchmark mode")
    args = parser.parse_args()
    if not 6 <= args.capture_dispatch <= 12:
        parser.error("--capture-dispatch must be between 6 and 12")
    import torch
    import triton
    module = load_reference(args.source, args.dtype)
    projection = None
    if args.case:
        from gemm_shapes import SHAPES
        projection = next((s for s in SHAPES if s.name == args.case), None)
        if projection is None:
            parser.error(f"Unknown FLUX.2 case: {args.case}")
        shape = (projection.m, projection.n, projection.k)
    else:
        shape = dict(smoke=(257, 513, 512), smoke_short=(129, 257, 256),
                     smoke_long=(257, 513, 768), input=(4112, 55296, 6144),
                     output=(4112, 6144, 24576))[args.shape]
    m, n, k = shape
    plan = PLANS[args.plan]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    native_hash = hashlib.sha256((Path(triton.__file__).parent / "_C/libtriton.so").read_bytes()).hexdigest()
    record = dict(shape=shape, group_size=1, cluster_size=1, dtype=args.dtype, provider=args.provider,
                  source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  compiler_sha256=native_hash, torch=torch.__version__, hip=torch.version.hip,
                  triton=triton.__version__, mode=args.mode)
    record["plan"] = plan.name if args.provider == "grouped" else None
    if projection:
        record.update(case=projection.record(),
                      reference_route="aiter-tdm" if projection.flydsl_selected else "existing-fallback",
                      direct_aiter_diagnostic=args.provider == "aiter" and not projection.flydsl_selected)
    if args.provider == "grouped" and (k % 128 or k < 256 or (k // 128) % 2):
        record.update(status="unsupported", reason="fixed depth-2 cross-tile schedule requires K divisible by 256; no input padding or fallback used")
        args.output.write_text(json.dumps(record, indent=2) + "\n")
        print(args.output, record["status"], flush=True)
        return
    options = plan.kernel_constants(m, n, k, args.programs)
    if args.mode == "compile":
        from triton.compiler import ASTSource
        from triton.backends.compiler import GPUTarget
        fn = module.grouped_gemm_tdm_list_kernel
        signature = dict(group_a_ptrs="*i64", group_b_ptrs="*i64", group_c_ptrs="*i64",
                         group_gemm_sizes="*i32", g_lds="*i32")
        if args.provider != "grouped":
            parser.error("CPU compile mode is for the grouped kernel")
        constants = dict(options)
        if plan.specializes_groups():
            constants["group_size"] = 1
        else:
            signature["group_size"] = "i32"
        source = ASTSource(fn, signature, constants,
                           attrs={(i,): [["tt.divisibility", 16]] for i in range(5)})
        kernel = triton.compile(source, target=GPUTarget("hip", "gfx1250", 32),
                                options=plan.compiler_options(module))
        for ext in ["ttir", "ttgir", "llir", "amdgcn", "hsaco"]:
            value = kernel.asm[ext]
            p = args.output.with_suffix("." + ext)
            p.write_bytes(value) if isinstance(value, bytes) else p.write_text(value)
        record.update(status="CPU compiled; GPU validation pending", metadata=kernel.metadata._asdict())
    else:
        if Path("/home/sujasper/triton-optimization/fb-triton").exists():
            raise RuntimeError("GPU execution belongs on the authorized target")
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        props = torch.cuda.get_device_properties(0)
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        assert bdf.lower() == os.environ["BENCHMARK_EXPECTED_BDF"].lower(), bdf
        assert triton.runtime.driver.active.get_current_target().arch == "gfx1250"
        torch.manual_seed(42)
        dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
        a = torch.randn((m, k), device="cuda", dtype=dtype)
        weight = torch.randn((n, k), device="cuda", dtype=dtype)
        cfg = plan.launch_config(args.programs)
        if args.provider == "grouped":
            prepared = module._make_grouped_gemm_args([a], [weight.T], config=cfg)
            out = prepared[-1][0]
            cfg = prepared[-2]
            kernel = runtime_kernel(module, prepared)
            record["runtime_kernel_metadata"] = kernel.metadata._asdict()
            if kernel.metadata.shared > 327680 or kernel.metadata.global_scratch_size:
                raise RuntimeError("Compiled launch exceeds the experiment LDS/scratch budget")
            if args.mode in ("correctness", "graph-check", "capture"):
                args.output.with_suffix(".amdgcn").write_text(kernel.asm["amdgcn"])
                args.output.with_suffix(".hsaco").write_bytes(kernel.asm["hsaco"])

            def launch():
                module._perf_fn(*prepared[:-1])
                return out
        else:
            if args.dtype != "bf16":
                raise ValueError("AITER/TLX comparison baselines use the BF16 FLUX contract")
            out = torch.empty((m, n), device=a.device, dtype=dtype)
            if args.provider == "aiter":
                from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm
                # Match SGLang's shape-aware tile policy for inventory cases.
                tile_m = (256 if ((m + 255) // 256) * ((n + 255) // 256) >= props.multi_processor_count else 128) if projection else 256
                cfg = dict(block_m=tile_m, block_n=256, block_k=128, stages=2,
                           m_waves=2, n_waves=4, group_m=4, interleave=True, split_k=1, layout="nt")

                def launch():
                    return gemm_a16w16_tdm(a, weight.T, out=out, bias=None, **cfg)
            elif args.provider == "torch-fallback":
                cfg = dict(operation="torch.nn.functional.linear", proxy=True,
                           caveat="standalone eager/graph proxy; excludes surrounding torch.compile fusion")

                def launch():
                    nonlocal out
                    out = torch.nn.functional.linear(a, weight, bias=None)
                    return out
        record["addresses"] = dict(a=a.data_ptr(), weight=weight.data_ptr(), out=out.data_ptr())
        record["config"] = cfg
        args.output.write_text(json.dumps(record, indent=2, default=str) + "\n")

        for repetition in range(3):
            out.fill_(float("nan"))
            print("LAUNCH-BEGIN", args.provider, args.dtype, shape, repetition, flush=True)
            launch()
            print("LAUNCH-RETURNED", flush=True)
            torch.cuda.synchronize()
            print("LAUNCH-COMPLETED", flush=True)
            metrics = validate(torch, a, weight, out)
        record.update(correctness=metrics, config=cfg, bdf=bdf,
                      compute_units=props.multi_processor_count, status="correctness passed")
        args.output.write_text(json.dumps(record, indent=2, default=str) + "\n")
        if args.mode == "capture":
            # Three correctness dispatches + warmups + one capture.
            # The profiler selects the same numbered matching dispatch. Reference GEMMs never
            # match the provider-specific include regex.
            eager = out.clone()
            for repetition in range(args.capture_dispatch - 4):
                launch()
                torch.cuda.synchronize()
                print("ATT-WARMUP-COMPLETED", repetition, flush=True)
            out.fill_(float("nan"))
            print("ATT-TARGET-BEGIN", flush=True)
            launch()
            torch.cuda.synchronize()
            print("ATT-TARGET-COMPLETED", flush=True)
            torch.testing.assert_close(out, eager, atol=0, rtol=0)
            record.update(status="capture dispatch correctness passed",
                          matching_dispatches=args.capture_dispatch,
                          captured_dispatch=args.capture_dispatch,
                          capture_correctness=validate(torch, a, weight, out))
        if args.mode in ("benchmark", "graph-check"):
            from graph_timing import capture_graph, measure_graphs
            eager = out.clone()
            print("GRAPH-CAPTURE-BEGIN", flush=True)
            graph = capture_graph(torch, launch, eager, 5)
            print("GRAPH-CAPTURE-COMPLETED", flush=True)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, eager, atol=0, rtol=0)
            validate(torch, a, weight, out)
            record.update(status="correctness and graph passed; no timing")
            if args.mode == "benchmark":
                samples, _ = measure_graphs(torch, {"grouped": graph}, ["grouped"], 5, 21)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, eager, atol=0, rtol=0)
                validate(torch, a, weight, out)
                us = statistics.median(samples["grouped"])
                record.update(status="correctness and graph passed; measured", median_us=us,
                              useful_tflops=2*m*n*k/us/1e6, samples_us=samples["grouped"],
                              timing_protocol="five calls/graph,21 GPU-event rounds; metadata allocated before timing")
    args.output.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(args.output, record["status"], flush=True)


if __name__ == "__main__":
    main()
