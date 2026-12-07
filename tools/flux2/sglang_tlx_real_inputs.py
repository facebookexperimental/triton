"""Audit both grouped schedules on the first real input of each FLUX.2 shape.

The SGLang audit copy returns its native result. These extra launches and
high-precision checks belong to a separate validation process, never timing.
"""
import json
import os
from pathlib import Path

import torch

from bench_grouped_gemm import validate
from grouped_gemm_plans import PLANS
from sglang_tlx_linear import MAIN_SHAPES, grouped_linear_2d

_seen = set()


def audit(x, weight, bias, native):
    shape = (x.shape[0], weight.shape[0], x.shape[1])
    if shape not in MAIN_SHAPES or shape in _seen:
        return
    assert bias is None and x.dtype == weight.dtype == torch.bfloat16
    case = MAIN_SHAPES[shape]
    record = dict(case=case, shape=shape, input_stride=x.stride(), weight_stride=weight.stride(),
                  native_returned_to_model=True, schedules={})
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        record['native_vs_fp32'] = validate(torch, x, weight, native)
        for name in ('baseline_256', 'small_128x256'):
            result = grouped_linear_2d(x, weight, PLANS[name])
            torch.cuda.synchronize()
            metrics = validate(torch, x, weight, result)
            error = result.float() - native.float()
            metrics.update(equal_native=bool(torch.equal(result, native)),
                           differing_elements=int(torch.count_nonzero(error).item()),
                           elements=result.numel(), max_abs_vs_native=error.abs().max().item(),
                           nrmse_vs_native=(error.square().mean().sqrt() / native.float().square().mean().sqrt().clamp_min(1e-30)).item())
            record['schedules'][name] = metrics
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    root = Path(os.environ['FLUX2_REAL_INPUT_AUDIT_DIR'])
    root.mkdir(parents=True, exist_ok=True)
    (root / f'{case}.json').write_text(json.dumps(record, indent=2) + '\n')
    _seen.add(shape)
    print('FLUX2-REAL-INPUT-AUDIT ' + json.dumps(record), flush=True)
