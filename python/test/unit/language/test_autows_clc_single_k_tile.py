import os
import subprocess
import sys

import pytest
import torch
import triton
import triton.language as tl


def _is_sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


@triton.jit
def _clc_gemm(A, B, C, M, N, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
              INIT: tl.constexpr, DP: tl.constexpr, SES: tl.constexpr):
    a_desc = tl.make_tensor_descriptor(A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(B, shape=[K, N], strides=[N, 1], block_shape=[BLOCK_K, BLOCK_N])
    c_desc = tl.make_tensor_descriptor(C, shape=[M, N], strides=[N, 1], block_shape=[BLOCK_M, BLOCK_N])
    grid_n = tl.cdiv(N, BLOCK_N)
    sched = tl.clc_tile_scheduler()
    while tl.condition(sched.is_valid(), warp_specialize=True, data_partition_factor=DP, separate_epilogue_store=SES):
        offs_m = (sched.tile_id[0] // grid_n) * BLOCK_M
        offs_n = (sched.tile_id[0] % grid_n) * BLOCK_N
        acc = tl.full((BLOCK_M, BLOCK_N), INIT, dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_K)):
            a = a_desc.load([offs_m, k * BLOCK_K])
            b = b_desc.load([k * BLOCK_K, offs_n])
            acc = tl.dot(a, b, acc, allow_tf32=False)
        c_desc.store([offs_m, offs_n], acc.to(tl.bfloat16))
        sched = sched.advance()


def _run(init, dp, ses):
    triton.knobs.nvidia.use_meta_ws = True
    BLOCK_M, BLOCK_N, BLOCK_K = 128 * dp, 128, 64
    M, N, K = 4096, 4096, BLOCK_K
    A = torch.randint(-1, 2, (M, K), device="cuda").to(torch.bfloat16)
    B = torch.randint(-1, 2, (K, N), device="cuda").to(torch.bfloat16)
    C = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
    grid = ((M // BLOCK_M) * (N // BLOCK_N), )
    _clc_gemm[grid](A, B, C, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, init, dp, ses, num_warps=4, num_stages=4)
    torch.cuda.synchronize()
    assert torch.equal(C.float(), A.float() @ B.float() + init)


@pytest.mark.skipif(not _is_sm100(), reason="Requires sm_100")
@pytest.mark.parametrize("init", [0.0, 1.0])
@pytest.mark.parametrize("dp, ses", [(1, True), (2, True), (2, False)])
def test_autows_clc_single_k_tile(init, dp, ses):
    """With one K tile the MMA sits directly in the CLC tile loop. With data
    partitioning and a TMEM-initialized accumulator, the tile claim landed in
    one partition and was cloned into the others, so they claimed different
    tiles and hung. Runs in a subprocess so a hang fails the test instead of
    stalling the suite."""
    driver = (f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); "
              f"from test_autows_clc_single_k_tile import _run; _run({init}, {dp}, {ses}); print('OK')")
    env = {**os.environ, "TRITON_ALWAYS_COMPILE": "1"}
    try:
        proc = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, timeout=120, env=env)
    except subprocess.TimeoutExpired:
        pytest.fail(f"init={init} dp={dp} ses={ses} hung (no result in 120 s)")
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr
