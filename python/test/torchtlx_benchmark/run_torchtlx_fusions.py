# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""Gate and benchmark TorchTLX fusion cases against stock PT2."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import types
from unittest import mock

import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
REL_L2_TOL = 1e-2
_LAUNCH = re.compile(r"^\s+(?:(extern_kernels\.\w+)\(|(\w+)\.run\()", re.M)


class GateFailure(AssertionError):
    pass


def load_runtime(case) -> None:
    global torch, triton
    import torch as torch_module
    import triton as triton_module  # @manual=//triton:triton
    import triton.language.extra.tlx.inductor.registry  # noqa: F401

    torch = torch_module
    triton = triton_module
    case.torch = torch_module


def attention(q, k, v, *, use_flex=False):
    return flex_attention(q, k, v) if use_flex else F.scaled_dot_product_attention(q, k, v)


def select_idle_amd_device() -> None:
    selectors = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    if not torch.version.hip or any(os.environ.get(name) for name in selectors):
        return
    try:
        output = subprocess.check_output(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showbus", "--json"],
            text=True,
            timeout=10,
        )
    except FileNotFoundError:
        return
    states = {state["PCI Bus"].lower(): state for state in json.loads(output).values()}
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        state = states.get(bus)
        if state is not None and int(state["GPU use (%)"]) == 0:
            devices.append((int(state["VRAM Total Used Memory (B)"]), index))
    if not devices:
        raise RuntimeError("No idle AMD GPU available; select a device explicitly to run here")
    _, index = min(devices)
    torch.cuda.set_device(index)


def discover_cases() -> dict[str, object]:
    cases = {}
    for path in sorted(_HERE.glob("*_[0-9][0-9]_*.py")):
        case = importlib.import_module(f"torchtlx_benchmark.{path.stem}")
        if case.NAME != path.stem:
            raise ValueError(f"case name {case.NAME!r} does not match {path.name}")
        cases[case.NAME] = case
    return cases


def parse_args(cases):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=cases, default=next(iter(cases)))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--select-idle-amd-device", action="store_true", help="Select an idle AMD GPU before running")
    parser.add_argument("--check-only", action="store_true", help="Run correctness gates without timing")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rep", type=int, default=50)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--gpu-time", action="store_true",
                        help="Also report summed GPU kernel time (kineto, warm cache) for launch-bound shapes")
    selected, _ = parser.parse_known_args()
    cases[selected.case].add_arguments(parser)
    args = parser.parse_args()
    if min(args.samples, args.warmup, args.rep) <= 0:
        parser.error("--samples, --warmup and --rep must be positive")
    return args


def selected_shapes(case, args) -> tuple[dict[str, object], ...]:
    shapes = tuple(dict(shape) for shape in getattr(case, "SHAPES", ({}, )))
    for key in {key for shape in shapes for key in shape}:
        override = getattr(args, key, None)
        if override is None:
            continue
        matching = [shape for shape in shapes if shape.get(key) == override]
        if matching:
            shapes = tuple(matching)
        else:
            for shape in shapes:
                shape[key] = override
    return shapes


def flatten(output):
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, (tuple, list)):
        return [t for item in output for t in flatten(item)]
    return []


def relative_l2(output, reference) -> float:
    worst = 0.0
    for out, ref in zip(flatten(output), flatten(reference), strict=True):
        if out.shape != ref.shape:
            raise AssertionError(f"shape {out.shape} != reference {ref.shape}")
        out, ref = out.double(), ref.double()
        if not bool(torch.isfinite(out).all() & torch.isfinite(ref).all()):
            return float("inf")
        ref_sq = float(ref.square().sum())
        err_sq = float((out - ref).square().sum())
        error = (err_sq / ref_sq)**0.5 if ref_sq else err_sq**0.5
        worst = max(worst, error)
    return worst


def gate(case, label, output, reference) -> None:
    error = relative_l2(output, reference)
    tol = getattr(case, "REL_L2_TOL", REL_L2_TOL)
    ok = error <= tol
    print(f"GATE {'PASS' if ok else 'FAIL'} {label}: rel_l2={error:.3e} tol={tol:.0e}")
    if not ok:
        raise GateFailure(f"{label}: relative-L2 gate failed")


@contextlib.contextmanager
def report_engaged(variant, phase):
    """Print the kernels each compiled graph launches, so a delta can be traced to a TLX kernel or not."""
    from torch._inductor.graph import GraphLowering

    codes = []
    with mock.patch.object(GraphLowering, "save_output_code", codes.append):
        yield
    for index, code in enumerate(codes):
        kernels = [extern or name for extern, name in _LAUNCH.findall(code.split("def call(", 1)[-1])]
        tlx = sorted({name for name in kernels if "tlx" in name})
        print(f"ENGAGED {variant} {phase} graph{index}: tlx=[{', '.join(tlx)}] launches=[{', '.join(kernels)}]")


def compile_variant(case, inputs, variant):
    config = case.BASELINE_CONFIG if variant == "baseline" else case.CANDIDATE_CONFIG
    compile_context = getattr(case, "compile_context", contextlib.nullcontext)
    models = getattr(case, "comparison_models", lambda: (case.model, case.model))()
    model = models[variant == "candidate"]
    with torch._inductor.config.patch(config), compile_context(variant):
        if isinstance(model, types.FunctionType):
            original = model
            model = types.FunctionType(original.__code__.replace(co_name=variant), original.__globals__, variant,
                                       original.__defaults__, original.__closure__)
            model.__kwdefaults__ = original.__kwdefaults__
        compiled = torch.compile(model, fullgraph=True, options=config)
        from torch._inductor.utils import run_and_get_code

        output, code = run_and_get_code(compiled, *inputs)
    torch.cuda.synchronize()
    return compiled, output, "\n".join(code)


def report_engagement(case, code) -> None:
    """Print what the candidate's forward graph shipped, so a 1.0x row shows whether TLX was offered."""
    kernels = sorted(set(re.findall(r"def (triton_\w+)\(", code)))
    extern = sorted(set(re.findall(r"extern_kernels\.(\w+)\(", code)))
    tlx = bool(re.search(r"\btlx[._]\w", code))
    print(f"ENGAGED forward tlx_code={'yes' if tlx else 'no'} kernels={','.join(kernels) or '-'} "
          f"extern={','.join(extern) or '-'}")
    markers = getattr(case, "CANDIDATE_CODE_MARKERS", ())
    if markers:
        missing = [marker for marker in markers if marker not in code]
        print("MARKERS PASS" if not missing else f"MARKERS MISS {missing}")


def gradients(output, inputs, grad_inputs, grad_outputs):
    tensors = tuple(inputs[i] for i in grad_inputs)
    return torch.autograd.grad(tuple(flatten(output)), tensors, grad_outputs, retain_graph=True, allow_unused=True)


def bench_us(fn, args) -> float:
    return float(triton.testing.do_bench(fn, warmup=args.warmup, rep=args.rep, return_mode="median")) * 1000


def gpu_us(fn, args) -> float:
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(args.rep):
            fn()
        torch.cuda.synchronize()
    return sum(event.self_device_time_total for event in prof.key_averages()) / args.rep


def time_interleaved(case, args, functions, phase) -> None:
    timers = {"": bench_us, "gpu_": gpu_us} if args.gpu_time else {"": bench_us}
    samples = {(prefix, variant): [] for prefix in timers for variant in functions}
    for sample in range(args.samples):
        order = ("baseline", "candidate") if sample % 2 == 0 else ("candidate", "baseline")
        for prefix, timer in timers.items():
            for variant in order:
                samples[prefix, variant].append(timer(functions[variant], args))
        print(f"{phase} sample={sample + 1} " +
              " ".join(f"{prefix}{variant}_us={samples[prefix, variant][-1]:.3f}" for prefix in timers
                       for variant in ("baseline", "candidate")))
    results = []
    for prefix in timers:
        baseline = statistics.median(samples[prefix, "baseline"])
        candidate = statistics.median(samples[prefix, "candidate"])
        results.append(f"{prefix}baseline_us={baseline:.3f} {prefix}candidate_us={candidate:.3f} "
                       f"{prefix}speedup={baseline / candidate:.3f}x")
    print(f"FINAL {phase} {case.problem()} " + " ".join(results))


def run_case(case, args) -> None:
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    print(f"case={case.NAME} {case.problem()} device={device}:{props.name} "
          f"pci={props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0")
    torch.manual_seed(0)
    inputs = case.make_inputs()
    grad_inputs = getattr(case, "GRAD_INPUTS", ())
    for i in grad_inputs:
        inputs[i].requires_grad_(True)
    torch._dynamo.reset()
    compiled, outputs, code = {}, {}, {}
    for variant in ("baseline", "candidate"):
        compiled[variant], outputs[variant], code[variant] = compile_variant(case, inputs, variant)
    report_engagement(case, code["candidate"])
    gate(case, "forward candidate vs baseline", outputs["candidate"], outputs["baseline"])
    if grad_inputs:
        run_backward(case, args, inputs, grad_inputs, outputs)
    if args.check_only:
        return
    del outputs
    functions = {variant: (lambda fn=fn: fn(*inputs)) for variant, fn in compiled.items()}
    time_interleaved(case, args, functions, "forward")


def run_backward(case, args, inputs, grad_inputs, outputs) -> None:
    torch.manual_seed(1)
    grad_outputs = tuple(torch.randn_like(t) / max(1, t.shape[-1])**0.5 for t in flatten(outputs["baseline"]))
    functions = {
        variant: (lambda out=out: gradients(out, inputs, grad_inputs, grad_outputs))
        for variant, out in outputs.items()
    }
    grads = {}
    for variant, fn in functions.items():
        with report_engaged(variant, "backward"):
            grads[variant] = fn()
    gate(case, "gradients candidate vs baseline", grads["candidate"], grads["baseline"])
    eager_grads = gradients(case.model(*inputs), inputs, grad_inputs, grad_outputs)
    for variant in grads:
        print(f"INFO {variant} gradients vs eager: rel_l2={relative_l2(grads[variant], eager_grads):.3e}")
    del grads, eager_grads
    if not args.check_only:
        time_interleaved(case, args, functions, "backward")


def main() -> None:
    cases = discover_cases()
    args = parse_args(cases)
    if args.list:
        for case in cases.values():
            print(f"{case.NAME}: {getattr(case, 'SHAPES', ())}")
        return
    case = cases[args.case]
    load_runtime(case)
    if args.select_idle_amd_device:
        select_idle_amd_device()
    failures = []
    for shape in selected_shapes(case, args):
        for name, value in shape.items():
            setattr(args, name, value)
        case.configure(args)
        try:
            run_case(case, args)
        except GateFailure as error:
            failures.append(f"{case.problem()}: {error}")
    if failures:
        sys.exit("gate failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
