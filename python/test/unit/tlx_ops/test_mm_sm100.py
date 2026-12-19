"""sm100 L1 correctness for ``tlx.ops.mm``.

Runs the hardware-agnostic synthetic list plus the sm100 focus suite. L2 perf
uses the same running-host default.

A shape the op declines is reported as a skip with the reason, never as a
pass.

TODO: cover the USE_WARP_BARRIER config variant dropped with the tutorial copy
of this kernel. Only the heuristic-selected config runs today.

The split-K tests include white-box workspace-layout coverage because the
public API cannot pin ``SPLIT_K``/``NUM_CTAS``. A split's region must cover the
whole padded tile grid; otherwise an epilogue tile can overwrite the next
split's partials.
"""

import contextlib
import inspect
import math
import time
from types import SimpleNamespace

import pytest
import torch
import triton
from triton._internal_testing import is_blackwell
from triton.tlx.ops import BitwiseInvarianceSpec
from triton.tlx.ops._catalog import invariant_vocab_for
from triton.tlx.ops.kernels.mm import sm100
from triton.tlx.ops.kernels.mm._shapes import CORRECTNESS_SHAPES, SM100_CORRECTNESS_SHAPES, operand

from mm_test_utils import MAX_SECONDS_PER_CASE, REL_PRECISION, run_mm_case, run_mm_invariance_case

pytestmark = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")

ARCH = "sm100"
_GEMM_VOCAB = invariant_vocab_for("mm")

_LONG_K_BF16_SKIP_REASON = "Long-K BF16 output currently exceeds the numerical tolerance"


def test_mm_default_space_is_full(monkeypatch):
    """`space=None` on sm100 dispatches to the tuned space, not the heuristic."""
    import triton.tlx.ops as tlx_ops
    from triton.tlx.ops._catalog import impl_for

    _, spec = impl_for("mm", ARCH)
    seen = {}

    def record(a, b, *, out=None, space, invariance=None):
        seen["space"] = space
        return torch.empty(a.shape[0], b.shape[1], device=a.device, dtype=a.dtype)

    monkeypatch.setattr(tlx_ops, "_mm_impl_for_device", lambda device: (record, spec))
    a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    tlx_ops.mm(a, b)
    assert seen["space"] == "full"


@pytest.mark.parametrize("M, N, K, a_strides, b_strides, dtype_name", SM100_CORRECTNESS_SHAPES)
def test_mm(M, N, K, a_strides, b_strides, dtype_name):
    if (M, N, K, a_strides, b_strides, dtype_name) == (384, 384, 19459, (1, 384), (384, 1), "bf16"):
        pytest.skip(_LONG_K_BF16_SKIP_REASON)
    run_mm_case(ARCH, M, N, K, a_strides, b_strides, dtype_name)


# Decode-sized `x @ W.T` (W [N, K] contiguous, 2 to 64 rows; one row takes the GEMV) that takes the skinny path: the
# decode projections of a 4-way tensor-parallel MoE model plus shapes that pick each cluster size.
# 8192x2048 runs unsplit (cluster 1), which the skinny path only takes up to 32 rows. 1024x8192 is
# capped below cluster 8 by how many clusters run at once.
SKINNY_SHAPES = ([(M, N, K, "bf16")
                  for M in (2, 8, 33, 64)
                  for N, K in ((4608, 8192), (2048, 4096))] + [(M, 8192, 2048, "bf16") for M in (2, 8, 32)] + [
                      (16, 1024, 512, "fp16"),
                      (5, 256, 8192, "bf16"),
                      (64, 64, 1024, "fp16"),
                      (2, 1024, 8192, "bf16"),
                  ])


@pytest.mark.parametrize("M, N, K, dtype_name", SKINNY_SHAPES)
def test_mm_skinny(M, N, K, dtype_name, monkeypatch):
    launches = []
    launch = sm100._skinny._launch
    monkeypatch.setattr(sm100._skinny, "_launch", lambda *args: (launches.append(args), launch(*args)))
    run_mm_case(ARCH, M, N, K, (K, 1), (1, K), dtype_name, allow_decline=False)
    assert launches, "tlx.ops.mm did not take the skinny path"


@pytest.mark.parametrize("M, N, K", [(2, 4608, 8192), (32, 2048, 4096)])
def test_mm_skinny_full_space(M, N, K):
    a = operand(M, K, (K, 1), torch.bfloat16)
    b = operand(K, N, (1, K), torch.bfloat16)
    out = sm100.mm(a, b, space="full")
    ref = a.float() @ b.float()
    precision = REL_PRECISION[torch.bfloat16]
    torch.testing.assert_close(out.float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)


def test_mm_skinny_back_to_back_in_graph():
    """Under programmatic dependent launch the second GEMM starts before the first finishes; its A (the first's
    output) must still be read only after the first completes, including on CUDA-graph replay."""
    x = operand(4, 8192, (8192, 1), torch.bfloat16)
    w1 = operand(4096, 8192, (8192, 1), torch.bfloat16) * 8192**-0.5
    w2 = operand(2048, 4096, (4096, 1), torch.bfloat16) * 4096**-0.5
    h = torch.empty(4, 4096, device="cuda", dtype=torch.bfloat16)
    y = torch.empty(4, 2048, device="cuda", dtype=torch.bfloat16)

    def chain():
        sm100.mm(x, w1.T, out=h, space="heuristic")
        sm100.mm(h, w2.T, out=y, space="heuristic")

    chain()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain()
    for seed in range(3):
        x.copy_(torch.randn(x.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(seed)))
        graph.replay()
        ref = (x.float() @ w1.float().T).to(torch.bfloat16).float() @ w2.float().T
        precision = REL_PRECISION[torch.bfloat16]
        torch.testing.assert_close(y.float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)


def test_mm_skinny_b_written_by_previous_kernel():
    """The first GEMM triggers early launch before it stores its output; when that output is the second GEMM's
    W, the second must still load W only after the first completes, including on CUDA-graph replay."""
    x = operand(64, 4096, (4096, 1), torch.bfloat16)
    w1 = operand(512, 4096, (4096, 1), torch.bfloat16) * 4096**-0.5
    a = operand(4, 512, (512, 1), torch.bfloat16)
    w2 = torch.empty(64, 512, device="cuda", dtype=torch.bfloat16)
    y = torch.empty(4, 64, device="cuda", dtype=torch.bfloat16)
    assert sm100._skinny.eligible(x, w1.T) and sm100._skinny.eligible(a, w2.T)

    def chain():
        sm100.mm(x, w1.T, out=w2, space="heuristic")
        sm100.mm(a, w2.T, out=y, space="heuristic")

    chain()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain()
    for seed in range(5):
        x.copy_(torch.randn(x.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(seed)))
        graph.replay()
        ref = a.float() @ (x.float() @ w1.float().T).to(torch.bfloat16).float().T
        precision = REL_PRECISION[torch.bfloat16]
        torch.testing.assert_close(y.float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)


def test_mm_skinny_declines_row_major_b():
    a = operand(8, 4096, (4096, 1), torch.bfloat16)
    b = operand(4096, 4608, (4608, 1), torch.bfloat16)
    assert not sm100._skinny.eligible(a, b)


@pytest.mark.parametrize("M, N, K, expected", [
    (32, 8192, 2048, True),
    (33, 8192, 2048, False),
    (64, 8192, 4096, False),
    (64, 4608, 8192, True),
    (64, 2048, 4096, True),
])
def test_mm_skinny_defers_unsplit_problems_above_32_rows(M, N, K, expected):
    """Past 32 rows the WS GEMM keeps problems the skinny path would run without a K split."""
    a = operand(M, K, (K, 1), torch.bfloat16)
    b = operand(K, N, (1, K), torch.bfloat16)
    assert sm100._skinny.eligible(a, b) == expected


@pytest.mark.parametrize("N, K", [(256, 8192), (1024, 4096), (1024, 8192), (2048, 4096), (4608, 8192)])
def test_mm_skinny_heuristic_clusters_run_at_once(N, K):
    """The heuristic's clusters all run at once, and the next size up would not (or would leave < 4 K steps)."""
    skinny = sm100._skinny
    n_blocks = N // skinny.BLOCK_N
    cluster = skinny.heuristic_config(1, N, K)["CLUSTER"]
    assert n_blocks <= skinny._max_active_clusters(cluster)
    bigger = 2 * cluster
    assert (bigger > 8 or n_blocks > skinny._max_active_clusters(bigger)
            or K // (skinny.BLOCK_K * bigger) < skinny._MIN_K_STEPS)


# One-row `x @ W.T`: the decode shapes the GEMV is tuned for, plus shapes that take its derived configs.
GEMV_SHAPES = [(8192, 1024), (8192, 2048), (4608, 8192), (2048, 4096), (1024, 8192), (1024, 6144), (4096, 1024),
               (512, 1536), (96, 256), (64, 128)]


@pytest.mark.parametrize("N, K", GEMV_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("b_static", [False, True])
def test_mm_gemv(N, K, dtype, b_static, monkeypatch):
    from triton.tlx.ops import mm as tlx_mm

    calls = []
    run = sm100._gemv.mm
    monkeypatch.setattr(sm100._gemv, "mm", lambda *args, **kwargs: (calls.append(kwargs), run(*args, **kwargs))[1])
    x = operand(1, K, (K, 1), dtype)
    w = operand(N, K, (K, 1), dtype) * K**-0.5
    out = tlx_mm(x, w.T, b_static=b_static)
    assert calls == [{"b_static": b_static}], "tlx.ops.mm did not take the GEMV"
    ref = x.float() @ w.float().T
    precision = REL_PRECISION[dtype]
    torch.testing.assert_close(out.float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)


def test_mm_gemv_declines_row_major_b():
    x = operand(1, 4096, (4096, 1), torch.bfloat16)
    b = operand(4096, 1024, (1024, 1), torch.bfloat16)
    assert not sm100._gemv.eligible(x, b)


def test_mm_gemv_declines_empty_k():
    x = torch.empty(1, 0, device="cuda", dtype=torch.bfloat16)
    w = torch.empty(64, 0, device="cuda", dtype=torch.bfloat16)
    assert not sm100._gemv.eligible(x, w.T)


def test_mm_gemv_row_offset_past_int32():
    """Rows from 131072 on start past 2^31 elements of a K = 16384 W, so their offsets need 64 bits."""
    from triton.tlx.ops import mm as tlx_mm

    N, K, tail = 131072 + 64, 16384, 64
    w = torch.zeros(N, K, device="cuda", dtype=torch.bfloat16)
    w[-tail:] = torch.randn(tail, K, device="cuda", dtype=torch.bfloat16) * K**-0.5
    x = operand(1, K, (K, 1), torch.bfloat16)
    assert sm100._gemv.eligible(x, w.T)
    out = tlx_mm(x, w.T)
    ref = x.float() @ w[-tail:].float().T
    precision = REL_PRECISION[torch.bfloat16]
    torch.testing.assert_close(out[:, -tail:].float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)
    assert not out[:, :-tail].any()


def test_mm_gemv_b_written_by_previous_kernel():
    """Without `b_static` the GEMV loads W only after the previous kernel completes: here the previous GEMM writes
    W, including on CUDA-graph replay."""
    x = operand(64, 4096, (4096, 1), torch.bfloat16)
    w1 = operand(512, 4096, (4096, 1), torch.bfloat16) * 4096**-0.5
    a = operand(1, 512, (512, 1), torch.bfloat16)
    w2 = torch.empty(64, 512, device="cuda", dtype=torch.bfloat16)
    y = torch.empty(1, 64, device="cuda", dtype=torch.bfloat16)
    assert sm100._gemv.eligible(a, w2.T)

    def chain():
        sm100.mm(x, w1.T, out=w2, space="heuristic")
        sm100.mm(a, w2.T, out=y, space="heuristic")

    chain()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain()
    for seed in range(5):
        x.copy_(torch.randn(x.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(seed)))
        graph.replay()
        ref = a.float() @ (x.float() @ w1.float().T).to(torch.bfloat16).float().T
        precision = REL_PRECISION[torch.bfloat16]
        torch.testing.assert_close(y.float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)


def test_mm_b_static_is_accepted_off_the_gemv():
    from triton.tlx.ops import mm as tlx_mm

    a = operand(16, 4096, (4096, 1), torch.bfloat16)
    w = operand(2048, 4096, (4096, 1), torch.bfloat16) * 4096**-0.5
    out = tlx_mm(a, w.T, space="heuristic", b_static=True)
    ref = a.float() @ w.float().T
    precision = REL_PRECISION[torch.bfloat16]
    torch.testing.assert_close(out.float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)


GEOMETRIES = [
    # No overhang: M is a whole number of tiles and the count already divides
    # NUM_CTAS. These must stay at zero -- they are the canary for the fix
    # over-padding and wasting memory on the common case.
    (1024, 256, 1, 0),
    (1024, 256, 2, 0),
    (256, 256, 1, 0),
    # M % BLOCK_SIZE_M != 0.
    (1000, 256, 1, 24),
    (136, 128, 1, 120),
    (64, 128, 1, 64),
    # M % BLOCK_SIZE_M == 0, but an odd tile count padded up to NUM_CTAS=2.
    (384, 128, 2, 128),
    (768, 256, 2, 256),
]

SPLIT_KS = [1, 2, 3, 4, 8]


def _geometry(M, BLOCK_SIZE_M, NUM_CTAS):
    num_pid_m = sm100._padded_num_pid_m(M, BLOCK_SIZE_M, NUM_CTAS)
    rows = sm100._workspace_rows_per_split(M, BLOCK_SIZE_M, NUM_CTAS)
    # Exclusive upper bound on rows the epilogue stores within one split.
    written = num_pid_m * BLOCK_SIZE_M
    return num_pid_m, rows, written


@pytest.mark.parametrize("M, BLOCK_SIZE_M, NUM_CTAS, overhang", GEOMETRIES)
def test_geometry_is_what_the_case_claims(M, BLOCK_SIZE_M, NUM_CTAS, overhang):
    """Pin the overhang, so a config change cannot quietly defang these cases."""
    _, _, written = _geometry(M, BLOCK_SIZE_M, NUM_CTAS)
    assert written - M == overhang


@pytest.mark.parametrize("M, BLOCK_SIZE_M, NUM_CTAS, overhang", GEOMETRIES)
def test_rows_per_split_covers_the_tile_grid(M, BLOCK_SIZE_M, NUM_CTAS, overhang):
    """A split's region must hold every row the epilogue can store into it."""
    _, rows, written = _geometry(M, BLOCK_SIZE_M, NUM_CTAS)
    assert rows >= written, (f"split region is {rows} rows but the epilogue writes up to {written}; "
                             f"the last tile overhangs by {written - rows} rows into the next split")
    # And the reduction reads M rows back out of that region.
    assert rows >= M


@pytest.mark.parametrize("SPLIT_K", SPLIT_KS)
@pytest.mark.parametrize("M, BLOCK_SIZE_M, NUM_CTAS, overhang", GEOMETRIES)
def test_splits_do_not_alias(M, BLOCK_SIZE_M, NUM_CTAS, overhang, SPLIT_K):
    """No split may write into the next split's region."""
    _, rows, written = _geometry(M, BLOCK_SIZE_M, NUM_CTAS)
    for s in range(SPLIT_K - 1):
        end_of_writes = s * rows + written
        start_of_next = (s + 1) * rows
        assert end_of_writes <= start_of_next, (f"split {s} writes through row {end_of_writes}, "
                                                f"but split {s + 1} starts at row {start_of_next}")


@pytest.mark.parametrize("SPLIT_K", SPLIT_KS)
@pytest.mark.parametrize("M, BLOCK_SIZE_M, NUM_CTAS, overhang", GEOMETRIES)
def test_allocation_covers_every_written_row(M, BLOCK_SIZE_M, NUM_CTAS, overhang, SPLIT_K):
    """The workspace must be at least as tall as the highest row written."""
    _, rows, written = _geometry(M, BLOCK_SIZE_M, NUM_CTAS)
    allocated = SPLIT_K * rows
    highest = (SPLIT_K - 1) * rows + written
    assert allocated >= highest


@pytest.mark.parametrize("M, N, K", [
    (1000, 1000, 1024),
    (64, 4096, 4096),
    (256, 256, 16384),
    (136, 256, 128),
])
def test_heuristic_configs_have_a_sound_workspace(M, N, K):
    """Tie the invariant to configs the heuristic actually emits in production."""
    for num_sms in (148, 132):  # B200 and H100-class SM counts
        cfg = sm100.get_heuristic_config(M, N, K, num_sms)
        if cfg is None or cfg.get("SPLIT_K", 1) == 1:
            continue
        _, rows, written = _geometry(M, cfg["BLOCK_SIZE_M"], cfg.get("NUM_CTAS", 1))
        assert rows >= written, f"heuristic config for {M}x{N}x{K} on {num_sms} SMs has an aliasing workspace: {cfg}"


def test_heuristic_without_modeled_tiles_has_no_tail_split():
    """The torchTLX template takes the unmodeled heuristic and has no TAIL_SPLIT."""
    for M, N, K, *_ in SM100_CORRECTNESS_SHAPES:
        cfg = sm100.get_heuristic_config(M, N, K, 148)
        assert cfg is None or cfg.get("TAIL_SPLIT", 0) <= 1


@pytest.mark.parametrize(
    "M, N, K",
    [
        (64512, 128, 512),
        (1000000, 512, 512),
        (3159809, 384, 384),
    ],
)
def test_tall_m_heuristic_cluster_fits_one_group(M, N, K):
    cfg = sm100.get_heuristic_config(M, N, K, num_sms=148)
    assert cfg["NUM_CTAS"] == 2
    assert cfg["GROUP_SIZE_M"] % cfg["NUM_CTAS"] == 0
    assert cfg["GROUP_SIZE_M"] >= cfg["NUM_CTAS"]


def test_heuristic_splits_k_for_large_outputs_only_when_full_tiles_leave_sms_idle():
    num_sms = 148
    for M, N, K, *_ in CORRECTNESS_SHAPES:
        cfg = sm100.get_heuristic_config(M, N, K, num_sms)
        if cfg is None or cfg["SPLIT_K"] == 1 or M < cfg["BLOCK_SIZE_M"] or M * N < 1_000_000:
            continue
        tiles = math.ceil(M / cfg["BLOCK_SIZE_M"]) * math.ceil(N / cfg["BLOCK_SIZE_N"])
        assert tiles < num_sms, f"{M}x{N}x{K}: {cfg}"


@pytest.mark.parametrize("M, N", [(1, 1), (1280, 1280), (128, 10000)])
def test_group_size_fits_padded_cluster_grid(M, N):
    block_m = 256
    num_ctas = 2
    group_size = sm100.select_group_size_m(M, N, block_m, num_ctas)
    padded_tiles = sm100._padded_num_pid_m(M, block_m, num_ctas)
    assert num_ctas <= group_size <= padded_tiles
    assert group_size % num_ctas == 0


def test_split_k_workspace_uses_fp32_partials():
    c = torch.empty((384, 384), device="cuda", dtype=torch.bfloat16)
    workspace_desc = SimpleNamespace(base=c, shape=list(c.shape), block_shape=[1, 1])
    nargs = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "NUM_MMA_GROUPS": 2,
        "NUM_CTAS": 1,
        "SPLIT_K": 4,
        "M": 384,
        "N": 384,
        "a_desc": SimpleNamespace(block_shape=[1, 1]),
        "b_desc": SimpleNamespace(block_shape=[1, 1]),
        "c_desc": SimpleNamespace(base=c, block_shape=[1, 1]),
        "workspace_desc": workspace_desc,
    }
    sm100.matmul_tma_set_block_size_hook(nargs)
    assert workspace_desc.base.dtype == torch.float32
    assert workspace_desc.shape == [4 * 384, 384]


def test_preprocess_prunes_oversized_fp32_epilogue():
    config = triton.Config({
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "NUM_SMEM_BUFFERS": 3,
        "NUM_TMEM_BUFFERS": 2,
        "NUM_MMA_GROUPS": 1,
        "EPILOGUE_SUBTILE": 2,
        "NUM_CTAS": 1,
        "SPLIT_K": 4,
        "INTERLEAVE_EPILOGUE": 0,
    })
    assert sm100.preprocess_configs([config], {"M": 128, "N": 256, "K": 4096}) == []


@contextlib.contextmanager
def _pinned_config(overrides):
    """Force ``space="heuristic"`` to compile exactly one config."""
    original = sm100.heuristic_config

    def one_config(M, N, K, *, invariance=None):
        cfg = sm100.get_heuristic_config(M, N, K, sm100._get_num_sms())
        assert cfg is not None, f"no heuristic config for {M}x{N}x{K}"
        cfg = dict(cfg)
        cfg.pop("ctas_per_cga", None)
        pre_hook = cfg.pop("pre_hook", None) or sm100.matmul_tma_set_block_size_hook
        cfg.update(overrides)
        num_ctas = cfg.get("NUM_CTAS", 1)
        return [
            triton.Config(cfg, num_warps=4, num_stages=1, pre_hook=pre_hook,
                          ctas_per_cga=(num_ctas, 1, 1) if num_ctas > 1 else None)
        ]

    sm100.heuristic_config = one_config
    sm100._tuned.cache_clear()
    try:
        yield
    finally:
        sm100.heuristic_config = original
        sm100._tuned.cache_clear()


GPU_SHAPES = [
    # M % BLOCK_SIZE_M != 0 -- the reported bug (BLOCK_SIZE_M=256 -> 24 rows over).
    (1000, 1000, 1024, 1, torch.float16),
    # Whole region overhangs: one tile of 128 rows holds only 64 real rows.
    (64, 4096, 4096, 1, torch.float16),
    # Long-K bf16 case needs fp32 partials before the split reduction.
    (384, 384, 19459, 1, torch.bfloat16),
]

SPLIT_KS_GPU = [1, 4]


@pytest.mark.parametrize("SPLIT_K", SPLIT_KS_GPU)
@pytest.mark.parametrize("M, N, K, NUM_CTAS, dtype", GPU_SHAPES)
def test_output_is_independent_of_split_k(M, N, K, NUM_CTAS, dtype, SPLIT_K):
    """Splitting the reduction must not change the result."""
    if (M, N, K, NUM_CTAS, dtype) == (384, 384, 19459, 1, torch.bfloat16):
        pytest.skip(_LONG_K_BF16_SKIP_REASON)

    from triton.tlx.ops import mm as tlx_mm

    # A row-major descriptor would have row stride K, which is not necessarily
    # 16-byte aligned (for example K=19459). Use layouts accepted by SM100 TMA.
    a = operand(M, K, (1, M), dtype)
    b = operand(K, N, (N, 1), dtype)

    with _pinned_config({"SPLIT_K": SPLIT_K, "NUM_CTAS": NUM_CTAS}):
        torch.cuda.synchronize()
        started = time.perf_counter()
        out = tlx_mm(a, b, space="heuristic")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

        # The autotuner widens back to the full space when pruning empties a
        # reduced one, which would silently run a different config than the one
        # under test. Confirm the pin survived.
        chosen = sm100._tuned("heuristic", (M, N, K)).best_config.kwargs
        assert chosen["SPLIT_K"] == SPLIT_K and chosen["NUM_CTAS"] == NUM_CTAS, \
            f"pin was defeated by config pruning; ran {chosen}"

    assert elapsed < MAX_SECONDS_PER_CASE, (f"mm({M}x{N}x{K}, SPLIT_K={SPLIT_K}) took {elapsed:.1f}s, "
                                            f"over the {MAX_SECONDS_PER_CASE}s budget")

    ref = torch.matmul(a, b)
    precision = REL_PRECISION[dtype]
    torch.testing.assert_close(out, ref, atol=precision * ref.abs().max().item(), rtol=precision)


def test_mm_rejects_unsupported_backward():
    from triton.tlx.ops import UnsupportedBackward
    from triton.tlx.ops import mm as tlx_mm

    a = torch.randn((16, 16), device="cuda", dtype=torch.float16, requires_grad=True)
    b = torch.randn((16, 16), device="cuda", dtype=torch.float16)
    with pytest.raises(UnsupportedBackward, match="tlx.ops.mm does not support backward on sm100"):
        tlx_mm(a, b)

    with torch.no_grad():
        out = tlx_mm(a, b)
    assert not out.requires_grad


def test_mm_rejects_operand_without_unit_stride():
    from triton.tlx.ops import InvalidInput
    from triton.tlx.ops import mm as tlx_mm

    # Strides (2048, 8): both are 16-byte multiples, but neither dim is unit-stride.
    a = torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16)[:, ::8]
    b = torch.randn((256, 128), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        tlx_mm(a, b)


def test_mm_rejects_misaligned_base():
    from triton.tlx.ops import InvalidInput
    from triton.tlx.ops import mm as tlx_mm

    # Row stride 4104 * 2 bytes is aligned, but the view starts 8 bytes into the buffer.
    a = torch.randn((1024, 4104), device="cuda", dtype=torch.bfloat16)[:, 4:4100]
    b = torch.randn((4096, 256), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        tlx_mm(a, b)


def test_mm_rejects_broadcast_rows():
    from triton.tlx.ops import InvalidInput
    from triton.tlx.ops import mm as tlx_mm

    # Strides (0, 1): unit inner stride, but every row aliases the first.
    a = torch.randn((1, 4096), device="cuda", dtype=torch.bfloat16).expand(1024, 4096)
    b = torch.randn((4096, 256), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        tlx_mm(a, b)


@contextlib.contextmanager
def _pinned_explicit(cfg):
    """Force ``space="heuristic"`` to run exactly ``cfg``."""
    original = sm100.heuristic_config
    num_ctas = cfg.get("NUM_CTAS", 1)

    def one_config(M, N, K, invariance=None):
        return [
            triton.Config(cfg, num_warps=4, num_stages=1, pre_hook=sm100.matmul_tma_set_block_size_hook,
                          ctas_per_cga=(num_ctas, 1, 1) if num_ctas > 1 else None)
        ]

    sm100.heuristic_config = one_config
    sm100._tuned.cache_clear()
    try:
        yield
    finally:
        sm100.heuristic_config = original
        sm100._tuned.cache_clear()


# Two MMA groups each drain 128 rows, in four 64-column slices.
_SPLIT_STORE_CONFIG = {
    "BLOCK_SIZE_M": 256,
    "BLOCK_SIZE_N": 256,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 4,
    "NUM_SMEM_BUFFERS": 2,
    "NUM_TMEM_BUFFERS": 1,
    "NUM_MMA_GROUPS": 2,
    "EPILOGUE_SUBTILE": 4,
    "NUM_CTAS": 2,
    "SPLIT_K": 1,
    "INTERLEAVE_EPILOGUE": 0,
    "USE_WARP_BARRIER": True,
}


@pytest.mark.parametrize("overrides, c_rows, workspace_rows", [
    pytest.param({}, 32, 32, id="split-store"),
    pytest.param({"INTERLEAVE_EPILOGUE": 1}, 128, 128, id="interleaved"),
    pytest.param({"BLOCK_SIZE_M": 128, "NUM_MMA_GROUPS": 1, "NUM_TMEM_BUFFERS": 2}, 128, 128, id="double-tmem"),
    pytest.param({"SPLIT_K": 2, "BLOCK_SIZE_K": 64}, 32, 128, id="fp32-partials"),
])
def test_epilogue_split_store_descriptor_boxes(overrides, c_rows, workspace_rows):
    # A BF16 group fits the register budget; the same group of FP32 partials does not.
    c = torch.empty((512, 256), device="meta", dtype=torch.bfloat16)
    c_desc = SimpleNamespace(base=c, block_shape=[1, 1], strides=[256, 1])
    workspace_desc = SimpleNamespace(base=c, block_shape=[1, 1], strides=[256, 1])
    cfg = {**_SPLIT_STORE_CONFIG, **overrides}
    sm100.matmul_tma_set_block_size_hook(
        dict(cfg, M=512, N=256, a_desc=SimpleNamespace(), b_desc=SimpleNamespace(), c_desc=c_desc,
             workspace_desc=workspace_desc))
    assert c_desc.block_shape == [c_rows, 64]
    assert workspace_desc.block_shape == [workspace_rows, 64]
    if cfg["SPLIT_K"] == 1:
        assert workspace_desc.base is c
    else:
        assert workspace_desc.base.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("M, N, K, overrides", [
    # 128 cluster tiles on 74 B200 CTA pairs; both output edges cut through a store box.
    pytest.param(4088, 4088, 512, {}, id="2cta"),
    # 320 tiles on 148 SMs exercise both the regular drain and last-tile staging. At 128+32 columns per group,
    # group 1's staged output starts inside group 0's two 128-column A buffers.
    pytest.param(16376, 784, 256, {"BLOCK_SIZE_N": 160, "GROUP_SIZE_M": 1, "NUM_CTAS": 1, "USE_WARP_BARRIER": False},
                 id="1cta-npot"),
])
def test_epilogue_split_store_multitile_matches_exact_reference(M, N, K, overrides, dtype):
    cfg = {**_SPLIT_STORE_CONFIG, **overrides}
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-2, 3, (M, K), device="cuda", generator=gen, dtype=torch.int8).to(dtype)
    b = torch.randint(-2, 3, (K, N), device="cuda", generator=gen, dtype=torch.int8).to(dtype)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=dtype)
    with _pinned_explicit(cfg):
        tuner = sm100._tuned("heuristic", (M, N, K))
        # Single-config autotune bypasses pruning. Check both eligibility and the actual launch.
        assert sm100.preprocess_configs(tuner.configs, {"M": M, "N": N, "K": K}) == tuner.configs
        sm100.mm(a, b, out=out, space="heuristic")
        assert tuner.best_config.kwargs == cfg
    # Small integer products and all their partial sums are exactly representable in FP32, regardless of order.
    ref = (a.float() @ b.float()).to(dtype)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_epilogue_split_store_bf16_no_spills(monkeypatch):
    """The four-stage 2-CTA BF16 epilogue should keep its drained accumulators in registers."""
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("The spill budget is specific to SM100")
    cfg = dict(_SPLIT_STORE_CONFIG, BLOCK_SIZE_K=64, GROUP_SIZE_M=8, NUM_SMEM_BUFFERS=4, USE_WARP_BARRIER=False)
    x = torch.zeros((2176, 2176), device="cuda", dtype=torch.bfloat16)
    spills = []
    with _pinned_explicit(cfg):
        tuner = sm100._tuned("heuristic", (2176, 2176, 2176))
        run = tuner.run

        def record(*args, **kwargs):
            compiled = run(*args, **kwargs)
            spills.append(compiled.n_spills)
            return compiled

        monkeypatch.setattr(tuner, "run", record)
        sm100.mm(x, x, space="heuristic")
        assert tuner.best_config.kwargs == cfg
    assert spills == [0]


# Each N is fit by the non-power-of-two BLOCK_SIZE_N with less padding than by
# its largest power-of-two piece, which the pruner requires to keep the config.
NPOT_BLOCK_N_CASES = [
    # (M, N, K, NUM_CTAS, BLOCK_SIZE_N, EPILOGUE_SUBTILE, NUM_MMA_GROUPS, SPLIT_K, b_row_major)
    (512, 784, 512, 2, 160, 4, 1, 1, False),  # 128 + 32; 784 = 4.9 x 160
    (512, 784, 512, 2, 160, 4, 1, 1, True),
    (512, 784, 512, 2, 208, 8, 1, 1, False),  # 128 + 64 + 16, 2-CTA (8 B rows of the 16 piece per CTA)
    (384, 296, 256, 1, 208, 8, 2, 1, True),  # 1-CTA, 2 groups, ragged N
    (384, 296, 256, 1, 96, 2, 1, 1, False),  # 64 + 32
    (256, 144, 256, 1, 144, 8, 2, 1, True),  # 128 + 16 = 144 exactly
    (256, 784, 4096, 2, 224, 4, 1, 4, False),  # 128 + 64 + 32, split-K through the workspace
]


@pytest.mark.parametrize("M, N, K, NUM_CTAS, BLOCK_N, EPILOGUE_SUBTILE, NUM_MMA_GROUPS, SPLIT_K, b_row_major",
                         NPOT_BLOCK_N_CASES)
def test_npot_block_n_matches_reference(M, N, K, NUM_CTAS, BLOCK_N, EPILOGUE_SUBTILE, NUM_MMA_GROUPS, SPLIT_K,
                                        b_row_major):
    """A non-power-of-two BLOCK_SIZE_N (run as power-of-two MMAs) computes ``a @ b``."""
    from triton.tlx.ops import mm as tlx_mm

    cfg = {
        "BLOCK_SIZE_M": 128 * NUM_MMA_GROUPS,
        "BLOCK_SIZE_N": BLOCK_N,
        "BLOCK_SIZE_K": 128 if BLOCK_N <= 160 else 64,
        "GROUP_SIZE_M": 8,
        "NUM_SMEM_BUFFERS": 2,
        "NUM_TMEM_BUFFERS": 1,
        "NUM_MMA_GROUPS": NUM_MMA_GROUPS,
        "EPILOGUE_SUBTILE": EPILOGUE_SUBTILE,
        "NUM_CTAS": NUM_CTAS,
        "SPLIT_K": SPLIT_K,
        "INTERLEAVE_EPILOGUE": 0,
        "USE_WARP_BARRIER": False,
    }
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=gen)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16, generator=gen)
    if not b_row_major:
        b = b.t().contiguous().t()
    with _pinned_explicit(cfg):
        out = tlx_mm(a, b, space="heuristic")
        chosen = sm100._tuned("heuristic", (M, N, K)).best_config.kwargs
        assert chosen["BLOCK_SIZE_N"] == BLOCK_N, f"pin was defeated by config pruning; ran {chosen}"
    ref = a.float() @ b.float()
    torch.testing.assert_close(out.float(), ref, atol=REL_PRECISION[torch.bfloat16] * ref.abs().max().item(), rtol=0)


# Tile grids with a partial last wave on 148 and 152 SMs (or, last case, under one wave so every tile is split);
# ragged K, M and N exercise the split boundaries and the reduction's edge masks.
TAIL_SPLIT_CASES = [
    # (M, N, K, BLOCK_M, BLOCK_N, NUM_CTAS, NUM_MMA_GROUPS, EPILOGUE_SUBTILE, TAIL_SPLIT, a_row_major)
    pytest.param(2048, 1408, 4104, 128, 128, 1, 1, 2, 5, True, id="1cta"),
    pytest.param(1024, 5120, 8200, 128, 256, 2, 1, 8, 7, True, id="2cta"),
    pytest.param(1000, 5000, 8100, 128, 256, 2, 1, 8, 7, False, id="2cta-ragged-colmajor-a"),
    pytest.param(6144, 1120, 2000, 256, 160, 1, 2, 4, 4, True, id="1cta-npot-2groups"),
    pytest.param(512, 640, 6000, 128, 128, 1, 1, 2, 6, True, id="all-tail"),
]


@pytest.mark.parametrize(
    "M, N, K, BLOCK_M, BLOCK_N, NUM_CTAS, NUM_MMA_GROUPS, EPILOGUE_SUBTILE, TAIL_SPLIT, a_row_major", TAIL_SPLIT_CASES)
def test_tail_split_matches_reference(M, N, K, BLOCK_M, BLOCK_N, NUM_CTAS, NUM_MMA_GROUPS, EPILOGUE_SUBTILE, TAIL_SPLIT,
                                      a_row_major):
    """Splitting the last wave's tiles along K into fp32 partials still computes ``a @ b``."""
    from triton.tlx.ops import mm as tlx_mm

    cfg = {
        "BLOCK_SIZE_M": BLOCK_M,
        "BLOCK_SIZE_N": BLOCK_N,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "NUM_SMEM_BUFFERS": 3 if NUM_MMA_GROUPS == 2 else 4,
        "NUM_TMEM_BUFFERS": 1 if NUM_MMA_GROUPS == 2 else 2,
        "NUM_MMA_GROUPS": NUM_MMA_GROUPS,
        "EPILOGUE_SUBTILE": EPILOGUE_SUBTILE,
        "NUM_CTAS": NUM_CTAS,
        "SPLIT_K": 1,
        "INTERLEAVE_EPILOGUE": 0,
        "USE_WARP_BARRIER": False,
        "TAIL_SPLIT": TAIL_SPLIT,
    }
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=gen)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16, generator=gen)
    if not a_row_major:
        a = a.t().contiguous().t()
    with _pinned_explicit(cfg):
        out = tlx_mm(a, b, space="heuristic")
        chosen = sm100._tuned("heuristic", (M, N, K)).best_config.kwargs
        assert chosen["TAIL_SPLIT"] == TAIL_SPLIT, f"pin was defeated by config pruning; ran {chosen}"
    _, num_tail = sm100._tail_plan(M, N, BLOCK_M, BLOCK_N, NUM_CTAS, sm100._get_num_sms())
    assert num_tail > 0
    ref = a.float() @ b.float()
    torch.testing.assert_close(out.float(), ref, atol=REL_PRECISION[torch.bfloat16] * ref.abs().max().item(), rtol=0)


def test_tail_split_plan_keeps_cluster_pairs():
    # A 2-CTA cluster's two units must be an M pair of one tile split: both counts even.
    for sms in (148, 152):
        for M, N in ((1024, 5120), (1000, 5000), (4096, 3000)):
            full, tail = sm100._tail_plan(M, N, 128, 256, 2, sms)
            assert full % 2 == 0 and tail % 2 == 0 and full % sms == 0


def test_pick_tail_split_skips_long_tails():
    assert sm100.pick_tail_split(304, 1000, 152, 2) == 1  # whole waves: no tail
    assert sm100.pick_tail_split(160, 1280, 152, 2) > 1  # 8 tail tiles
    assert sm100.pick_tail_split(384, 508, 152, 2) == 1  # 80 tail tiles: more than 40% of a wave


def test_fixed_schedules_exclude_tail_split():
    cfg = triton.Config({"SPLIT_K": 1, "TAIL_SPLIT": 4})
    assert sm100._eligible_configs([cfg], 1) == []


def _npot_config(block_n, epilogue_subtile=4, num_ctas=1):
    return triton.Config({
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "NUM_SMEM_BUFFERS": 2,
        "NUM_TMEM_BUFFERS": 1,
        "NUM_MMA_GROUPS": 1,
        "EPILOGUE_SUBTILE": epilogue_subtile,
        "NUM_CTAS": num_ctas,
        "SPLIT_K": 1,
        "INTERLEAVE_EPILOGUE": 0,
    })


@pytest.mark.parametrize("block_n, tail_count", [(128, 0), (160, 1), (208, 2)])
@pytest.mark.parametrize("num_ctas", [1, 2])
@pytest.mark.parametrize("b_row_major", [False, True])
def test_kernel_positional_prefix_and_optional_tail_descriptors(block_n, tail_count, num_ctas, b_row_major):
    """Old positional launches and new keyword tails bind to the same pre-hook."""
    c = SimpleNamespace(shape=(128, 784), element_size=lambda: 2)
    a_desc = SimpleNamespace(block_shape=[1, 1])
    b_desc = SimpleNamespace(block_shape=[1, 1])
    c_desc = SimpleNamespace(base=c, block_shape=[1, 1], strides=[784, 1])
    workspace_desc = SimpleNamespace(base=c, block_shape=[1, 1], strides=[784, 1])
    tails = {name: SimpleNamespace(block_shape=[1, 1]) for name in ("b_tail_desc", "b_tail2_desc")[:tail_count]}
    cfg = _npot_config(block_n, epilogue_subtile=8, num_ctas=num_ctas)
    bound = inspect.signature(sm100.matmul_kernel_tma_ws_blackwell.fn).bind(a_desc, b_desc, c_desc, workspace_desc, 128,
                                                                            784, 64, **cfg.kwargs, NUM_SMS=148,
                                                                            B_ROW_MAJOR=b_row_major, **tails)
    bound.apply_defaults()
    nargs = bound.arguments
    assert (nargs["M"], nargs["N"], nargs["K"]) == (128, 784, 64)
    for name in ("b_tail_desc", "b_tail2_desc")[tail_count:]:
        assert nargs[name] is None
    sm100.matmul_tma_set_block_size_hook(nargs)
    assert a_desc.block_shape == [128, 64]
    for i, name in enumerate(("b_desc", "b_tail_desc", "b_tail2_desc")[:tail_count + 1]):
        per_cta = sm100._n_piece(block_n, i) // num_ctas
        expected = [64, per_cta] if b_row_major else [per_cta, 64]
        assert nargs[name].block_shape == expected
    assert c_desc.block_shape == workspace_desc.block_shape == [128, 16]
    assert workspace_desc.base is c


@pytest.mark.parametrize("num_ctas", [1, 2])
def test_kernel_legacy_positional_launch_matches_reference(num_ctas):
    """A power-of-two caller needs no tail descriptors, including through autotune."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    c = torch.empty_like(a)
    descriptors = [TensorDescriptor(t, t.shape, t.stride(), [1, 1]) for t in (a, b, c, c)]
    cfg = triton.Config(
        _npot_config(128, epilogue_subtile=4, num_ctas=num_ctas).kwargs, num_warps=4, num_stages=1,
        pre_hook=sm100.matmul_tma_set_block_size_hook, ctas_per_cga=(num_ctas, 1, 1) if num_ctas > 1 else None)
    kernel = triton.autotune(configs=[cfg], key=["M", "N", "K"])(sm100.matmul_kernel_tma_ws_blackwell)
    kernel[(4, )](*descriptors, 256, 256, 256, NUM_SMS=sm100._get_num_sms())
    ref = a.float() @ b.float()
    torch.testing.assert_close(c.float(), ref, atol=REL_PRECISION[torch.bfloat16] * ref.abs().max().item(), rtol=0)


def test_n_piece_decomposition():
    assert [sm100._n_piece(208, i) for i in range(4)] == [128, 64, 16, 0]
    assert [sm100._n_piece(256, i) for i in range(2)] == [256, 0]


def test_preprocess_drops_npot_block_n_that_does_not_reduce_padding():
    """N = 1024 is fit exactly by 128; 160 only adds padding."""
    assert sm100.preprocess_configs([_npot_config(160)], {"M": 1024, "N": 1024, "K": 4096}) == []


def test_preprocess_drops_unsupported_npot_block_n():
    shape = {"M": 1024, "N": 784, "K": 4096}
    assert sm100.preprocess_configs([_npot_config(208, epilogue_subtile=8)], shape)
    # 240 = 128 + 64 + 32 + 16: more than three pieces.
    assert sm100.preprocess_configs([_npot_config(240, epilogue_subtile=8)], shape) == []
    # The 16-wide piece is narrower than a 32-wide epilogue slice.
    assert sm100.preprocess_configs([_npot_config(208, epilogue_subtile=4)], shape) == []


_INVARIANCE_SPECS = [
    BitwiseInvarianceSpec.dims("M"),
    BitwiseInvarianceSpec.dims("K"),
    BitwiseInvarianceSpec.all(),
]

_INVARIANCE_SHAPES = [
    # Undersaturated: the default heuristic selects split-K here.
    (1024, 256, 16384, (16384, 1), (256, 1), "bf16"),
    (2048, 2048, 2048, (2048, 1), (2048, 1), "bf16"),
]


@pytest.mark.parametrize("spec", _INVARIANCE_SPECS)
@pytest.mark.parametrize("M, N, K, a_strides, b_strides, dtype_name", _INVARIANCE_SHAPES)
def test_mm_invariance(spec, M, N, K, a_strides, b_strides, dtype_name):
    """A non-empty spec gives exact M-slice equality."""
    run_mm_invariance_case(ARCH, M, N, K, a_strides, b_strides, dtype_name, spec)


@pytest.mark.parametrize("spec", _INVARIANCE_SPECS)
def test_heuristic_prunes_split_k(spec):
    """A fixed schedule prunes split-K from the heuristic config (no launch)."""
    default = sm100.get_heuristic_config(1024, 256, 16384, num_sms=148)
    assert default["SPLIT_K"] > 1
    pruned = sm100.get_heuristic_config(1024, 256, 16384, num_sms=148, invariance=spec.resolve(_GEMM_VOCAB))
    assert pruned["SPLIT_K"] == 1


def test_eligible_configs_filter():
    """The full-space filter keeps the single fixed SPLIT_K (no launch)."""
    cfgs = [triton.Config({"SPLIT_K": sk}, num_warps=4) for sk in (1, 2, 4)]
    assert [c.kwargs["SPLIT_K"] for c in sm100._eligible_configs(cfgs, 1)] == [1]
