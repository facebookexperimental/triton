from types import SimpleNamespace

import pytest
import torch
import re
import triton
import triton.language as tl
from triton._internal_testing import is_hopper_or_newer, is_hip, is_hip_gfx1250
import triton.language.extra.tlx as tlx


@triton.jit
def tlx_square_non_ws(
    x_ptr,
    z_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EXPECTED_ARRIVAL_COUNT: tl.constexpr,
):
    """
    Test pairs of arrive/wait using different phases
    with a few random misc operations interleaved between them.

    To learn more about mbarrier phase, refer to:
    https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms-mbarrier

    Following patterns will cause mbarrier deadlock.
    TODO. add unit tests demonstrating mbarrier deadlock

    Case 1:
    arrive => wait(phase=1)

    Case 2:
    arrive => arrive => wait(phase=0)

    Case 3:
    wait(phase=0) => arrive
    """

    # prologue
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # mbarrier ops

    bars = tlx.alloc_barriers(num_barriers=1, arrive_count=EXPECTED_ARRIVAL_COUNT)  # create
    bar = tlx.local_view(bars, 0)

    x = tl.load(x_ptr + offsets, mask=mask)  # Do something

    p = 0
    tlx.barrier_arrive(bar=bar)  # Release
    tlx.barrier_wait(bar=bar, phase=p)  # Wait (proceed immediately)

    z = x * x  # Do something

    p = p ^ 1
    tlx.barrier_arrive(bar=bar)  # Release
    tlx.barrier_wait(bar=bar, phase=p)  # Wait (proceed immediately)

    tl.store(z_ptr + offsets, z, mask=mask)  # Do something

    p = p ^ 1
    tlx.barrier_arrive(bar=bar)  # Release
    tlx.barrier_wait(bar=bar, phase=0)  # Wait (proceed immediately)


@triton.jit
def tlx_square_ws(
    x_ptr,
    z_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EXPECTED_ARRIVAL_COUNT: tl.constexpr,
):
    # prologue
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE

    # mbarrier ops
    bars = tlx.alloc_barriers(num_barriers=2, arrive_count=EXPECTED_ARRIVAL_COUNT)  # create
    b0 = tlx.local_view(bars, 0)
    b1 = tlx.local_view(bars, 1)

    phase = 0
    with tlx.async_tasks():
        with tlx.async_task("default"):
            tlx.barrier_wait(bar=b1, phase=phase ^ 1)

            # Placeholder block to do something

            tlx.barrier_arrive(bar=b0)  # Release

        with tlx.async_task(num_warps=4):
            tlx.barrier_wait(bar=b0, phase=phase)  # Wait

            # Some arith ops TODO. add WS
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            z = x * x
            tl.store(z_ptr + offsets, z, mask=mask)

            tlx.barrier_arrive(bar=b0)  # Wait


def run_tlx_square(func, BLOCK_SIZE, device, expected_arrival_count=1):
    # prepare inputs
    torch.manual_seed(0)
    size = 98432
    x = torch.rand(size, device=device)
    z = torch.empty_like(x)
    z_ref = torch.empty_like(x)

    n_elements = x.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]), )

    kernel = func[grid](x, z, n_elements, BLOCK_SIZE, expected_arrival_count)

    z_ref = x * x

    torch.testing.assert_close(z, z_ref, check_dtype=False)
    return kernel


# Unit test for arrive/wait
@pytest.mark.skipif(not (is_hip_gfx1250() or is_hopper_or_newer()), reason="Need Hopper or newer or AMD gfx1250")
@pytest.mark.parametrize("BLOCK_SIZE", [(1024)])
def test_wait_arrive_non_ws(BLOCK_SIZE, device):
    expected_arrival_count = 4 if is_hip() else 1
    kernel = run_tlx_square(tlx_square_non_ws, BLOCK_SIZE, device, expected_arrival_count=expected_arrival_count)
    # ASSERT in ttgir
    ttgir = kernel.asm["ttgir"]
    if is_hip():
        assert ((ttgir.count("amdgpu.init_barrier") == 1) and (ttgir.count("amdgpu.read_barrier_phase") == 3)
                and (ttgir.count("amdgpu.arrive_barrier") == 3)), f"TTGIR {ttgir}"
    else:
        assert ((ttgir.count("ttng.init_barrier") == 1) and (ttgir.count("ttng.wait_barrier") == 3)
                and (ttgir.count("ttng.barrier_expect") == 0)
                and (ttgir.count("ttng.arrive_barrier") == 3)), f"TTGIR {ttgir}"


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
@pytest.mark.parametrize("BLOCK_SIZE", [(1024)])
def test_wait_arrive_ws(BLOCK_SIZE, device):
    kernel = run_tlx_square(tlx_square_ws, BLOCK_SIZE, device)

    # ASSERT in ttgir
    ttgir = kernel.asm["ttgir"]
    assert ((ttgir.count("ttng.init_barrier") == 2) and (ttgir.count("ttng.wait_barrier") == 2)
            and (ttgir.count("ttng.barrier_expect") == 0) and (ttgir.count("ttng.arrive_barrier") == 2)
            and (ttgir.count("default {") == 1) and (ttgir.count("partition0") == 1)), f"TTGIR {ttgir}"


@triton.jit
def tlx_square_warp_barrier(
    x_ptr,
    z_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NUM_WARPS: tl.constexpr,
):
    """
    Warp-specialized kernel demonstrating perThread barrier arrives with SMEM.
    Producer loads global → stores SMEM → arrives (perThread, no bar.sync).
    Consumer waits → loads SMEM → computes z=x*x → stores global → arrives.

    This mirrors the GEMM epilogue pattern where local_load from shared memory
    is followed by barrier_arrive to signal the buffer is consumed.
    """
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE

    # Warp barriers: each thread arrives independently (no leader sync)
    bars = tlx.alloc_warp_barrier(num_barriers=2, num_warps=NUM_WARPS)
    b0 = tlx.local_view(bars, 0)
    b1 = tlx.local_view(bars, 1)

    # Shared memory buffer for producer-consumer data transfer
    buf = tlx.local_alloc((BLOCK_SIZE, ), tl.float32, 1)
    smem = tlx.local_view(buf, 0)

    phase = 0
    with tlx.async_tasks():
        with tlx.async_task("default"):
            tlx.barrier_wait(bar=b1, phase=phase ^ 1)
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements

            # Producer: load from global, store to SMEM
            x = tl.load(x_ptr + offsets, mask=mask)
            tlx.local_store(smem, x)
            # KEY PATTERN: SMEM write → perThread arrive (no bar.sync)
            tlx.barrier_arrive(bar=b0)

        with tlx.async_task(num_warps=4):
            tlx.barrier_wait(bar=b0, phase=phase)

            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            # Consumer: load from SMEM, compute, store to global
            data = tlx.local_load(smem)
            z = data * data
            tl.store(z_ptr + offsets, z, mask=mask)
            # KEY PATTERN: SMEM read → perThread arrive (no bar.sync)
            tlx.barrier_arrive(bar=b0)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
@pytest.mark.parametrize("BLOCK_SIZE", [(1024)])
@pytest.mark.parametrize("num_warps", [4])
def test_alloc_warp_barrier(BLOCK_SIZE, num_warps, device):
    torch.manual_seed(0)
    size = 98432
    x = torch.rand(size, device=device)
    z = torch.empty_like(x)
    n_elements = x.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]), )
    kernel = tlx_square_warp_barrier[grid](
        x,
        z,
        n_elements,
        BLOCK_SIZE,
        num_warps,
        num_warps=num_warps,
    )

    z_ref = x * x
    torch.testing.assert_close(z, z_ref, check_dtype=False)

    # Verify TTGIR: warp-specialized with perThread arrives
    ttgir = kernel.asm["ttgir"]
    assert "perThread" in ttgir, f"Expected perThread attrs in TTGIR:\n{ttgir}"
    assert "ttng.arrive_barrier" in ttgir, f"Expected arrive_barrier in TTGIR:\n{ttgir}"

    # Verify LLIR: perThread arrives use per-thread lowering (no leader predicate)
    llir = kernel.asm["llir"]
    # Per-thread arrive emits unpredicated: mbarrier.arrive.shared::cta.b64 _, [$0]
    assert "mbarrier.arrive.shared::cta.b64 _, [$0]" in llir, (
        f"Expected unpredicated per-thread mbarrier.arrive in LLIR:\n{llir}")
    # Leader pattern would emit predicated: @$0 mbarrier.arrive
    assert "@$0 mbarrier.arrive" not in llir, f"Unexpected leader-predicated mbarrier.arrive in LLIR:\n{llir}"
    # No bar.sync immediately before mbarrier.arrive (membar pass should skip
    # perThread arrives for both full-range and per-buffer SMEM hazards).
    # Other bar.sync may exist (e.g. before wait_barrier) — that's fine.

    assert not re.search(r"barrier\.cta\.sync.*\n.*mbarrier\.arrive",
                         llir), (f"Unexpected bar.sync before mbarrier.arrive in LLIR:\n{llir}")


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
def test_barrier_live_range(device):

    @triton.jit
    def bar_live_kernel():
        # an intentional early return here to check that we're considering dominance when inserting inval bar ops
        pid = tl.program_id(axis=0)
        if pid == 258:
            return

        # use bars1 after bars2/3 init
        bars1 = tlx.alloc_barriers(num_barriers=tl.constexpr(1), arrive_count=1)

        bars2 = tlx.alloc_barriers(num_barriers=tl.constexpr(1), arrive_count=2)
        tlx.barrier_arrive(bars2[0])
        # No-op wait to avoid pruning.
        tlx.barrier_wait(bar=bars2[0], phase=1)

        bars3 = tlx.alloc_barriers(num_barriers=tl.constexpr(1), arrive_count=3)
        tlx.barrier_arrive(bars3[0])
        # No-op wait to avoid pruning.
        tlx.barrier_wait(bar=bars3[0], phase=1)

        # bars1 and bars2 should both be live here
        tlx.barrier_arrive(bars1[0])
        # No-op wait to avoid pruning.
        tlx.barrier_wait(bar=bars1[0], phase=0)

    torch.manual_seed(0)
    kernel = bar_live_kernel[(2, 1)]()
    ptx = kernel.asm["ptx"]

    # e.g. extract %1 and 1 from "mbarrier.init.shared::cta.b64 [%r1], 1;"
    pattern = r"mbarrier\.init\..*\.b64 \[(%r\d+)\], (\d+);"
    matches = re.findall(pattern, ptx)

    arrive_count_to_reg = {int(arrive_count): reg for reg, arrive_count in matches}
    assert len(arrive_count_to_reg) == 3, f"Expected 3 mbarrier init, got ptx: \n{ptx}"
    # Make sure they all have different registers (different SMEM addresses)
    assert arrive_count_to_reg[1] != arrive_count_to_reg[2], f"invalid reuse of SMEM, full ptx: \n{ptx}"
    assert arrive_count_to_reg[2] != arrive_count_to_reg[3], f"invalid reuse of SMEM, full ptx: \n{ptx}"
    assert arrive_count_to_reg[1] != arrive_count_to_reg[3], f"invalid reuse of SMEM, full ptx: \n{ptx}"


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
@pytest.mark.parametrize("BLOCK_SIZE", [(1024)])
def test_named_wait_arrive(BLOCK_SIZE, device):

    @triton.jit
    def add2_warp_specialized_pingpong_kernel(
        x_ptr,
        y_ptr,
        z_ptr,
        a_ptr,
        b_ptr,
        c_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        with tlx.async_tasks():
            with tlx.async_task("default"):
                tlx.named_barrier_wait(9, 256)
                tlx.named_barrier_arrive(10, 256)
                offsets = block_start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_elements
                x = tl.load(x_ptr + offsets, mask=mask)
                y = tl.load(y_ptr + offsets, mask=mask)
                output = x + y
                tl.store(z_ptr + offsets, output, mask=mask)
            with tlx.async_task(num_warps=4, registers=96):
                tlx.named_barrier_arrive(9, 256)
                tlx.named_barrier_wait(10, 256)
                offsets = block_start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_elements
                a = tl.load(a_ptr + offsets, mask=mask)
                b = tl.load(b_ptr + offsets, mask=mask)
                output = a + b
                tl.store(c_ptr + offsets, output, mask=mask)

    def dual_add(x, y, a, b):
        return x + y, a + b

    torch.manual_seed(0)
    size = 98432
    x = torch.rand(size, device=device)
    y = torch.rand(size, device=device)
    a = torch.rand(size, device=device)
    b = torch.rand(size, device=device)

    output1 = torch.empty_like(x)
    output2 = torch.empty_like(a)
    n_elements = output1.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]), )
    kernel = add2_warp_specialized_pingpong_kernel[grid](x, y, output1, a, b, output2, n_elements, BLOCK_SIZE)
    ttgir = kernel.asm["ttgir"]
    # Use regex to match barrier ops by barrier ID and thread count,
    # since SSA name suffixes (e.g. %c10_i32 vs %c10_i32_0) are unstable
    # across compiler pass changes.
    assert len(re.findall(r"ttng\.wait_barrier_named %c9_i32(?:_\d+)?, %c256_i32(?:_\d+)?", ttgir)) == 1
    assert len(re.findall(r"ttng\.arrive_barrier_named %c10_i32(?:_\d+)?, %c256_i32(?:_\d+)?", ttgir)) == 1
    assert len(re.findall(r"ttng\.arrive_barrier_named %c9_i32(?:_\d+)?, %c256_i32(?:_\d+)?", ttgir)) == 1
    assert len(re.findall(r"ttng\.wait_barrier_named %c10_i32(?:_\d+)?, %c256_i32(?:_\d+)?", ttgir)) == 1

    ref_out1, ref_out2 = dual_add(x, y, a, b)
    torch.testing.assert_close(output1, ref_out1, check_dtype=False)
    torch.testing.assert_close(output2, ref_out2, check_dtype=False)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
def test_barrier_wait_no_remote_view(device):
    """Test that barrier_wait does not allow remote_view of mbarrier."""

    @triton.jit
    def barrier_wait_remote_view_kernel():
        bars = tlx.alloc_barriers(num_barriers=tl.constexpr(1), arrive_count=1)
        bar = tlx.local_view(bars, 0)
        # Get remote view of the barrier
        remote_bar = tlx.remote_view(bar, 0)
        # This should raise an assertion error because barrier_wait does not support remote_view
        tlx.barrier_wait(remote_bar, phase=0)

    grid = lambda meta: (1, )
    with pytest.raises(triton.CompilationError) as e:
        barrier_wait_remote_view_kernel[grid](ctas_per_cga=(2, 1, 1))
    exc_msg = str(e.value)
    assert "barrier_wait" in exc_msg, f"Expected error about barrier_wait, but got: {exc_msg}"


# =============================================================================
# Test: named_barrier_wait in 1-warp async_task (DEADLOCKS)
# =============================================================================


def _run_kernel_diverge_both_1warp(result_queue):
    """Subprocess target: runs the deadlocking kernel and reports back."""
    try:
        import torch
        import triton
        import triton.language as tl
        import triton.language.extra.tlx as tlx

        @triton.jit
        def _kernel_diverge_both_1warp(output_ptr):
            """1-warp task, divergence on both sides -> DEADLOCKS."""
            with tlx.async_tasks():
                with tlx.async_task(num_warps=1):
                    if tlx.thread_id(axis=0) % 32 == 0:
                        tl.store(output_ptr + 1, 99)  # divergence BEFORE
                    tlx.named_barrier_wait(14, 32)
                    if tlx.thread_id(axis=0) % 32 == 0:
                        tl.store(output_ptr + 0, 5)  # divergence AFTER
                with tlx.async_task("default"):
                    pass

        output = torch.zeros(2, dtype=torch.int32, device="cuda")
        _kernel_diverge_both_1warp[(1, )](output, num_warps=4)
        torch.cuda.synchronize()
        result_queue.put(("PASS", output.cpu().tolist()))
    except Exception as e:
        result_queue.put(("ERROR", str(e)))


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
def test_named_barrier_wait_1warp_async_deadlock(device):
    """Test that named_barrier_wait(14, 32) in 1-warp async_task deadlocks.

    This test demonstrates a known deadlock scenario where a named barrier
    with divergent code on both sides deadlocks inside an async_task.
    The kernel is run in a subprocess with a timeout so a deadlock doesn't
    hang the entire test suite.
    """
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    proc = ctx.Process(target=_run_kernel_diverge_both_1warp, args=(result_queue, ))
    proc.start()
    proc.join(timeout=15)

    if proc.is_alive():
        proc.kill()
        proc.join(timeout=10)
        pytest.xfail("Kernel deadlocked as expected (known issue: named_barrier_wait "
                     "with divergent code on both sides inside async_task)")
    elif result_queue.empty():
        pytest.fail("Subprocess exited without producing a result")
    else:
        status, detail = result_queue.get()
        if status == "PASS":
            # If this passes, the bug has been fixed!
            pass
        else:
            pytest.fail(f"Kernel raised an error: {detail}")


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
def test_named_barrier_wait_1warp_async_deadlock_single_proc(device):
    """Same as test_named_barrier_wait_1warp_async_deadlock but runs in the
    current process for easier IR debugging. WARNING: will hang if the bug
    is present — use with a timeout (e.g. ``pytest --timeout=15``)."""

    @triton.jit
    def _kernel_diverge_both_1warp_sp(output_ptr):
        if tlx.thread_id(axis=0) % 32 == 0:
            tl.store(output_ptr + 1, 99)  # divergence BEFORE
        tlx.named_barrier_wait(14, 32)
        if tlx.thread_id(axis=0) % 32 == 0:
            tl.store(output_ptr + 0, 5)  # divergence AFTER

    output = torch.zeros(2, dtype=torch.int32, device=device)
    _kernel_diverge_both_1warp_sp[(1, )](output, num_warps=4)
    torch.cuda.synchronize()
    result = output.cpu().tolist()
    assert result[0] == 5, f"Expected output[0]=5, got {result[0]}"
    assert result[1] == 99, f"Expected output[1]=99, got {result[1]}"


# ---- AMD CDNA workgroup / cond barriers (tlx.workgroup_barrier, tlx.cond_barrier) ----


@triton.jit
def _workgroup_barrier_sum_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    # One workgroup, BLOCK lanes across several warps. Each lane publishes its input
    # into its own LDS slot, then every lane sums the WHOLE buffer -- so each lane
    # must observe every other (cross-warp) lane's store. workgroup_barrier provides
    # the LDS fence + rendezvous; without it the sum races and drops cross-warp
    # stores.
    off = tl.arange(0, BLOCK)
    smem = tlx.local_alloc((BLOCK, ), tl.int32, 1)
    buf = tlx.local_view(smem, 0)
    tlx.local_store(buf, tl.load(x_ptr + off))
    tlx.workgroup_barrier()
    total = tl.sum(tlx.local_load(buf))
    tl.store(out_ptr + off, total + tl.zeros((BLOCK, ), tl.int32))


@pytest.mark.skipif(not is_hip(), reason="Requires AMD (HIP)")
def test_amd_workgroup_barrier(device):
    BLOCK = 256  # 4 warps x 64 lanes -> exercises cross-warp LDS visibility
    x = torch.randint(-(2**20), 2**20, (BLOCK, ), device=device, dtype=torch.int32)
    out = torch.empty_like(x)
    compiled = _workgroup_barrier_sum_kernel[(1, )](x, out, BLOCK=BLOCK, num_warps=4)
    torch.cuda.synchronize()
    expected = torch.full((BLOCK, ), int(x.sum().item()), device=device, dtype=torch.int32)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    # Lowers to a fenced ttg.barrier bracketed by rocdl.sched.barrier fences.
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count("ttg.barrier") >= 1, f"TTGIR {ttgir}"
    assert ttgir.count("rocdl.sched.barrier") >= 2, f"TTGIR {ttgir}"


@triton.jit
def _cond_barrier_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    # Exercise the cond_barrier phase-shift bracket (cond_barrier(wg != 0) ...
    # cond_barrier(wg == 0), the split-M ping-pong pattern) around a
    # workgroup_barrier. The payload is a per-lane copy -- independent of the
    # (deliberately out-of-phase) barriers -- so the assertion checks what a unit
    # test can: the paired bracket compiles and RECONVERGES without deadlock (a
    # broken barrier-count contract would hang or drop the stores). cond_barrier's
    # cross-warp phase-shift correctness is covered by the grouped-gemm integration.
    off = tl.arange(0, BLOCK)
    wg = tlx.thread_id(0) // 256
    tlx.cond_barrier(wg != 0)
    tlx.workgroup_barrier()
    tlx.cond_barrier(wg == 0)
    tl.store(out_ptr + off, tl.load(x_ptr + off))


@pytest.mark.skipif(not is_hip(), reason="Requires AMD (HIP)")
def test_amd_cond_barrier(device):
    BLOCK = 512  # 8 warps -> two 256-lane warp-groups for the cond_barrier phase shift
    x = torch.randint(-(2**20), 2**20, (BLOCK, ), device=device, dtype=torch.int32)
    out = torch.empty_like(x)
    compiled = _cond_barrier_kernel[(1, )](x, out, BLOCK=BLOCK, num_warps=8)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x, atol=0, rtol=0)
    # The paired bracket lowers to two amdg.cond_barrier ops.
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count("amdg.cond_barrier") == 2, f"TTGIR {ttgir}"


@triton.jit
def _amd_cluster_ids(output):
    pid = tl.program_id(0)
    rank = tlx.cluster_cta_rank()
    tlx.cluster_barrier()
    tl.store(output + pid, pid * 16 + rank)


# 3.8 backport of Beta's test_amd_cluster_barrier_compiles: 3.8 has no AMD
# ctas_per_cga support, so clusters are requested via num_ctas instead.
@pytest.mark.parametrize("arch,num_ctas", [
    ("gfx1250", 1),
    ("gfx1250", 2),
    ("gfx1250", 4),
    ("gfx950", 1),
])
def test_amd_cluster_barrier_compiles(arch, num_ctas):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    options = dict(num_warps=4, num_ctas=num_ctas)
    source = ASTSource(_amd_cluster_ids, signature={"output": "*i32"})
    compiled = triton.compile(source, target=GPUTarget("hip", arch, 32 if arch == "gfx1250" else 64), options=options)
    ttgir = compiled.asm["ttgir"]
    assert "ttg.barrier local" in ttgir
    assert "amdg.cluster_barrier_arrive" in ttgir
    assert "amdg.cluster_barrier_wait" in ttgir
    assert "s_barrier" in compiled.asm["amdgcn"]
    multi_cta = num_ctas > 1
    assert ("s_barrier_signal -3" in compiled.asm["amdgcn"]) == multi_cta
    assert ("s_barrier_wait -3" in compiled.asm["amdgcn"]) == multi_cta


@pytest.mark.parametrize("scope", ["warp", 0, None])
def test_alloc_barriers_invalid_scope(scope):
    semantic = SimpleNamespace(builder=SimpleNamespace(options=SimpleNamespace(backend_name="cuda", arch="sm100")))
    with pytest.raises(AssertionError, match="scope must be 'cta' or 'cluster'"):
        tlx.alloc_barriers(tl.constexpr(1), scope=scope, _semantic=semantic)


@pytest.mark.parametrize("backend, arch", [("cuda", "sm80"), ("hip", "gfx950"), ("cpu", 0)])
def test_alloc_barriers_cluster_scope_unsupported_target(backend, arch):
    semantic = SimpleNamespace(builder=SimpleNamespace(options=SimpleNamespace(backend_name=backend, arch=arch)))
    with pytest.raises(AssertionError, match="cluster barrier scope requires NVIDIA sm90"):
        tlx.alloc_barriers(tl.constexpr(1), scope="cluster", _semantic=semantic)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer for cluster scope")
def test_alloc_barriers_nonconstant_scope(device):

    @triton.jit
    def nonconstant_scope_kernel(output_ptr):
        tlx.alloc_barriers(1, scope=tl.load(output_ptr))

    output = torch.zeros(1, dtype=torch.int32, device=device)
    with pytest.raises(triton.CompilationError, match="scope must be 'cta' or 'cluster'"):
        nonconstant_scope_kernel[(1, )](output)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer for cluster scope")
@pytest.mark.parametrize("scope", ["default", "cta", "cluster"])
# On 3.8, alloc_barriers fails for the logical (num_ctas > 1) model with any
# scope; beta supports it since D123453906.
@pytest.mark.parametrize("cluster_model", ["single", "physical"])
@pytest.mark.parametrize("num_barriers", [1, 3])
def test_alloc_barriers_cluster_scope(device, scope, cluster_model, num_barriers):

    @triton.jit
    def scope_kernel(output_ptr, SCOPE: tl.constexpr, NUM_BARRIERS: tl.constexpr):
        if SCOPE == "default":
            barriers = tlx.alloc_barriers(NUM_BARRIERS, arrive_count=3)
        else:
            barriers = tlx.alloc_barriers(NUM_BARRIERS, arrive_count=3, scope=SCOPE)
        for i in tl.static_range(NUM_BARRIERS):
            tlx.barrier_arrive(barriers[i], arrive_count=3)
            tlx.barrier_wait(barriers[i], phase=0)
        if tlx.cluster_cta_rank() == 0:
            tl.store(output_ptr, 1)
        tlx.cluster_barrier()

    options = {"num_warps": 4}
    if cluster_model == "logical":
        options["num_ctas"] = 2
    elif cluster_model == "physical":
        options["ctas_per_cga"] = (2, 1, 1)
    output = torch.zeros(1, dtype=torch.int32, device=device)
    grid = (2, ) if cluster_model == "physical" else (1, )
    kernel = scope_kernel[grid](output, SCOPE=scope, NUM_BARRIERS=num_barriers, **options)
    ttgir = kernel.asm["ttgir"]
    ptx = kernel.asm["ptx"]
    assert ttgir.count("ttng.init_barrier") == num_barriers
    assert ttgir.count("bCluster = true") == (num_barriers if scope == "cluster" else 0)
    fence = "fence.mbarrier_init.release.cluster"
    if scope == "cluster" and cluster_model != "single":
        assert ptx.count(fence) == 1
        assert ptx.index("mbarrier.init") < ptx.index(fence)
        assert ptx.index(fence) < ptx.index("mbarrier.arrive")
    else:
        assert fence not in ptx
    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer for cluster scope")
@pytest.mark.parametrize("cluster_position", [0, 1, 2])
def test_alloc_barriers_mixed_scope_bootstrap(device, cluster_position):

    @triton.jit
    def mixed_scope_kernel(output_ptr, CLUSTER_POSITION: tl.constexpr):
        bar0 = tlx.alloc_barriers(1, scope="cluster" if CLUSTER_POSITION == 0 else "cta")
        bar1 = tlx.alloc_barriers(1, scope="cluster" if CLUSTER_POSITION == 1 else "cta")
        bar2 = tlx.alloc_barriers(1, scope="cluster" if CLUSTER_POSITION == 2 else "cta")
        tlx.barrier_arrive(bar0[0])
        tlx.barrier_wait(bar0[0], phase=0)
        tlx.barrier_arrive(bar1[0])
        tlx.barrier_wait(bar1[0], phase=0)
        tlx.barrier_arrive(bar2[0])
        tlx.barrier_wait(bar2[0], phase=0)
        tl.store(output_ptr + tlx.cluster_cta_rank(), 1)

    output = torch.zeros(2, dtype=torch.int32, device=device)
    kernel = mixed_scope_kernel[(2, )](output, CLUSTER_POSITION=cluster_position, ctas_per_cga=(2, 1, 1), num_warps=4)
    ttgir = kernel.asm["ttgir"]
    ptx = kernel.asm["ptx"]
    assert ttgir.count("ttng.init_barrier") == 3
    assert ttgir.count("bCluster = true") == 1
    fence = "fence.mbarrier_init.release.cluster"
    arrive = "barrier.cluster.arrive.relaxed.aligned"
    wait = "barrier.cluster.wait.aligned"
    assert ptx.count("mbarrier.init.shared::cta.b64") == 3
    assert ptx.count(fence) == 1
    assert ptx.count(arrive) == 1
    assert ptx.count(wait) == 1
    assert ptx.rindex("mbarrier.init.shared::cta.b64") < ptx.index(fence)
    assert ptx.index(fence) < ptx.index(arrive) < ptx.index(wait)
    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
@pytest.mark.parametrize("num_ctas", [1, 2])
def test_cluster_scope_async_remote_shmem_store(num_ctas, device):
    """Cluster scope supplies initialization visibility for remote completions."""

    @triton.jit
    def remote_store_sum_kernel(input_ptr, output_ptr, M: tl.constexpr, N: tl.constexpr, BLOCK_M: tl.constexpr,
                                NUM_CTAS: tl.constexpr):
        BLOCK_N: tl.constexpr = triton.cdiv(N, NUM_CTAS)
        local_buffs = tlx.local_alloc((BLOCK_M, ), tl.float32, NUM_CTAS)
        barriers = tlx.alloc_barriers(num_barriers=NUM_CTAS, scope="cluster")
        for i in tl.static_range(1, NUM_CTAS):
            tlx.barrier_expect_bytes(barriers[i], BLOCK_M * tlx.size_of(tl.float32))
        cta_rank = tlx.cluster_cta_rank()
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = cta_rank * BLOCK_N + tl.arange(0, BLOCK_N)
        data = tl.load(input_ptr + offs_m[:, None] * N + offs_n[None, :])
        local_sum = tl.sum(data, axis=1)
        if cta_rank != 0:
            tlx.async_remote_shmem_store(dst=local_buffs[cta_rank], src=local_sum, remote_cta_rank=0,
                                         barrier=barriers[cta_rank])
        if cta_rank == 0:
            final_sum = local_sum
            for i in tl.static_range(1, NUM_CTAS):
                tlx.barrier_wait(barriers[i], phase=0)
                final_sum += tlx.local_load(local_buffs[i])
            tl.store(output_ptr + offs_m, final_sum)
        # Keep remote shared-memory owners alive until aggregation completes.
        tlx.cluster_barrier()

    torch.manual_seed(0)
    input_tensor = torch.randn((64, 256), dtype=torch.float32, device=device)
    output = torch.zeros(64, dtype=torch.float32, device=device)
    grid = lambda META: (triton.cdiv(64, META["BLOCK_M"]), META["NUM_CTAS"])
    kernel = remote_store_sum_kernel[grid](input_tensor, output, M=64, N=256, BLOCK_M=64, NUM_CTAS=num_ctas,
                                           num_warps=1, ctas_per_cga=(1, num_ctas, 1))
    ttgir = kernel.asm["ttgir"]
    assert ttgir.count("ttg.async_remote_shmem_store") == 1
    assert "ttng.fence_mbarrier_init_release_cluster" not in ttgir
    assert kernel.asm["ptx"].count("fence.mbarrier_init.release.cluster") == (1 if num_ctas > 1 else 0)
    torch.testing.assert_close(output, torch.sum(input_tensor, dim=1), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer")
def test_cluster_scope_async_remote_shmem_copy(device):
    """Bulk-copy completion uses compiler-owned barrier initialization."""

    @triton.jit
    def remote_copy_kernel(input_ptr, output_ptr, N: tl.constexpr):
        smem_buf = tlx.local_alloc((N, ), tl.float32, 1)
        barriers = tlx.alloc_barriers(num_barriers=1, scope="cluster")
        cta_rank = tlx.cluster_cta_rank()
        if cta_rank == 1:
            tlx.barrier_expect_bytes(barriers[0], N * tlx.size_of(tl.float32))
        if cta_rank == 0:
            offs = tl.arange(0, N)
            tlx.local_store(smem_buf[0], tl.load(input_ptr + offs))
            tlx.fence("async_shared")
            tlx.async_remote_shmem_copy(dst=smem_buf[0], src=smem_buf[0], remote_cta_rank=1, barrier=barriers[0])
        if cta_rank == 1:
            tlx.barrier_wait(barriers[0], phase=tl.constexpr(0))
            tl.store(output_ptr + tl.arange(0, N), tlx.local_load(smem_buf[0]))
        # Preserve the sender's source until the receiver has finished using it.
        tlx.cluster_barrier()

    input_tensor = torch.rand(1024, dtype=torch.float32, device=device)
    output = torch.zeros_like(input_tensor)
    kernel = remote_copy_kernel[(2, )](input_tensor, output, N=1024, num_warps=1, ctas_per_cga=(2, 1, 1))
    ttgir = kernel.asm["ttgir"]
    ptx = kernel.asm["ptx"]
    assert ttgir.count("ttg.async_remote_shmem_copy") == 1
    assert "ttng.fence_mbarrier_init_release_cluster" not in ttgir
    assert ptx.count("fence.mbarrier_init.release.cluster") == 1
    assert ptx.index("fence.mbarrier_init.release.cluster") < ptx.index("cp.async.bulk")
    assert ptx.count("fence.proxy.async.shared::cta") == 1
    assert ptx.count("mapa.shared::cluster") == 2
    assert ptx.count("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes") == 1
    torch.testing.assert_close(output, input_tensor)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Need Hopper or newer for cluster sync")
def test_cluster_scope_sync_ws(device):
    """Cluster scope bootstraps default and worker warps without manual init sync."""

    @triton.jit
    def cluster_scope_sync_ws_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
        bars = tlx.alloc_barriers(num_barriers=1, arrive_count=1, scope="cluster")
        cta_rank = tlx.cluster_cta_rank()
        with tlx.async_tasks():
            with tlx.async_task("default"):
                if cta_rank == 0:
                    tlx.barrier_arrive(bar=bars[0], remote_cta_rank=1)
            with tlx.async_task(num_warps=2):
                offsets = tl.arange(0, BLOCK_SIZE) + cta_rank * BLOCK_SIZE
                data = tl.load(x_ptr + offsets)
                if cta_rank == 1:
                    tlx.barrier_wait(bars[0], phase=0)
                tl.store(y_ptr + offsets, data)

    x = torch.arange(256, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    kernel = cluster_scope_sync_ws_kernel[(2, )](x, y, BLOCK_SIZE=128, num_warps=4, ctas_per_cga=(2, 1, 1))
    ttgir = kernel.asm["ttgir"]
    assert "ttng.fence_mbarrier_init_release_cluster" not in ttgir
    assert "ttng.cluster_arrive" not in ttgir
    assert "ttng.cluster_wait" not in ttgir
    ptx = kernel.asm["ptx"]
    assert ptx.count("fence.mbarrier_init.release.cluster") == 1
    assert "barrier.cluster.arrive.aligned" not in ptx
    assert ptx.count("barrier.cluster.arrive.relaxed.aligned") == 2
    assert ptx.count("barrier.cluster.wait.aligned") == 1
    torch.testing.assert_close(y, x)
