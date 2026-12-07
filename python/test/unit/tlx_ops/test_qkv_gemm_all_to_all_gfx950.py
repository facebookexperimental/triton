"""Multi-GPU tests for the gfx950 QKV FP8 GEMM fused with the Ulysses all-to-all (kernels/collectives/fused/
qkv_gemm_all_to_all): results against a torch reference + RCCL all_to_all_single, CUDA-graph replay, and a run
without the ready-flag waits that must fail (the flags are what make the result correct)."""
import os
import socket
import subprocess
import sys
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from triton.tlx.ops.kernels.collectives.fused.qkv_gemm_all_to_all import gfx950

_TIMEOUT_SECONDS = 900


def _gpus():
    """gfx950 GPUs visible to a fresh process (probing in this process would initialize CUDA before forking)."""
    probe = ("import torch; print(sum(1 for i in range(torch.cuda.device_count()) "
             "if 'gfx950' in torch.cuda.get_device_properties(i).gcnArchName))")
    try:
        return int(subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120).stdout)
    except (ValueError, subprocess.SubprocessError):
        return 0


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn(worker, world, *args):
    context = mp.start_processes(worker, args=(world, _free_port(), *args), nprocs=world, join=False,
                                 start_method="fork")
    deadline = time.monotonic() + _TIMEOUT_SECONDS
    try:
        # join() returns False whenever one process exits while others still run; it raises on a failed process.
        while not context.join(timeout=max(deadline - time.monotonic(), 1), grace_period=5):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{worker.__name__} exceeded {_TIMEOUT_SECONDS} s")
    except BaseException:
        for process in context.processes:
            if process.is_alive():
                process.kill()
        raise


def _init(rank, world, port):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=5))


def _operands(shape, rank, seed):
    """Rank-local x (E4M3 + per-row scales) and the shared gathered weight (E4M3 + per-column scales)."""
    k = 8192
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(shape.n, k, device="cuda", generator=gen) * 0.02
    ws = w.abs().amax(1).clamp_min(1e-12) / 448.0
    wq = (w / ws[:, None]).to(torch.float8_e4m3fn)
    gen.manual_seed(seed * 1000 + rank + 1)
    x = torch.randn(shape.rows, k, device="cuda", generator=gen)
    xs = x.abs().amax(1).clamp_min(1e-12) / 448.0
    xq = (x / xs[:, None]).to(torch.float8_e4m3fn)
    return xq, xs.contiguous(), wq.contiguous(), ws.contiguous()


def _reference(shape, xq, xs, wq, ws):
    import torch.distributed as dist

    qkv = ((xq.float() @ wq.float().T) * xs[:, None] * ws[None, :]).to(torch.bfloat16)
    qkv = qkv.view(shape.rows, shape.world, shape.group_width)
    send = qkv[:, :, :shape.qkv_width].transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return recv, qkv[:, :, shape.qkv_width:].transpose(0, 1).contiguous()


def _rel_err(got, want):
    return ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()


def _correctness_worker(rank, world, port):
    import torch.distributed as dist
    from triton.tlx.ops.kernels.collectives.fused.qkv_gemm_all_to_all import _shapes, gfx950

    _init(rank, world, port)
    shapes = [s for s in _shapes.CORRECTNESS if s.world == world]
    ws_ = gfx950.Workspace(max(s.rows for s in shapes), shapes[0].q_size, shapes[0].kv_size)
    try:
        for shape in shapes:
            for seed in (1, 2):  # two calls per shape: the flags hold the next epoch, never reset
                xq, xs, wq, wsc = _operands(shape, rank, seed)
                recv, gate = gfx950.qkv_gemm_all_to_all(xq, xs, wq, wsc, ws_)
                want_recv, want_gate = _reference(shape, xq, xs, wq, wsc)
                torch.cuda.synchronize()
                assert _rel_err(recv, want_recv) < 1e-2, (shape, seed, _rel_err(recv, want_recv))
                assert _rel_err(gate, want_gate) < 1e-2, (shape, seed, _rel_err(gate, want_gate))
        dist.barrier()
    finally:
        ws_.close()
        dist.destroy_process_group()


def _graph_worker(rank, world, port):
    import torch.distributed as dist
    from triton.tlx.ops.kernels.collectives.fused.qkv_gemm_all_to_all import _shapes, gfx950

    _init(rank, world, port)
    shape = _shapes.QKVShape(world, 1024)
    ws_ = gfx950.Workspace(shape.rows, shape.q_size, shape.kv_size)
    try:
        xq, xs, wq, wsc = _operands(shape, rank, 3)
        gfx950.qkv_gemm_all_to_all(xq, xs, wq, wsc, ws_)  # compile outside the capture
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
            recv, gate = gfx950.qkv_gemm_all_to_all(xq, xs, wq, wsc, ws_)
        with pytest.raises(ValueError, match="requires an unused workspace"):
            gfx950.qkv_gemm_all_to_all(xq, xs, wq, wsc, ws_, _skip_wait=True)
        for seed in (4, 5, 6):
            new_xq, new_xs, _, _ = _operands(shape, rank, seed)
            xq.copy_(new_xq)
            xs.copy_(new_xs)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            want_recv, want_gate = _reference(shape, xq, xs, wq, wsc)
            assert _rel_err(recv, want_recv) < 1e-2, (seed, _rel_err(recv, want_recv))
            assert _rel_err(gate, want_gate) < 1e-2, (seed, _rel_err(gate, want_gate))
        dist.barrier()
    finally:
        ws_.close()
        dist.destroy_process_group()


def _skip_wait_worker(rank, world, port):
    """With the flag waits dropped, the pull kernel copies send tiles before the peers' GEMMs write them, so recv must
    hold the poison left in the send buffers; with the waits (control, same setup) it must be correct. Guards the
    test against passing without the flags. All variants are compiled first and the ranks synchronized before each
    measured call: otherwise one rank's JIT compile let the peers' GEMMs finish before its pull kernel started."""
    import ctypes

    import torch.distributed as dist
    from triton.tlx.ops.kernels.collectives.fused.qkv_gemm_all_to_all import _shapes, gfx950

    _init(rank, world, port)
    shape = _shapes.QKVShape(world, 2048)
    try:
        xq, xs, wq, wsc = _operands(shape, rank, 7)
        for skip in (True, False):
            warm = gfx950.Workspace(shape.rows, shape.q_size, shape.kv_size)
            try:
                gfx950.qkv_gemm_all_to_all(xq, xs, wq, wsc, warm, _skip_wait=skip)
            finally:
                warm.close()
        want_recv, _ = _reference(shape, xq, xs, wq, wsc)
        remote = torch.ones(world, dtype=torch.bool)
        remote[rank] = False
        send_bytes = world * shape.rows * shape.qkv_width * 2
        for skip in (True, False):
            ws_ = gfx950.Workspace(shape.rows, shape.q_size, shape.kv_size)
            try:
                # 0xFFFF is a BF16 NaN: a tile copied before its GEMM wrote it shows up as NaN in recv.
                gfx950._check(
                    ws_._hip.hipMemset(ctypes.c_void_p(int(ws_.send_tab[rank].item())), 0xFF,
                                       ctypes.c_size_t(send_bytes)), "hipMemset")
                ws_.tile_map(shape.rows)
                torch.cuda.synchronize()
                dist.barrier()
                # Release all GPUs together so host/JIT skew cannot hide the missing flag waits.
                dist.all_reduce(torch.zeros(1, device="cuda"))
                recv, _ = gfx950.qkv_gemm_all_to_all(xq, xs, wq, wsc, ws_, _skip_wait=skip)
                torch.cuda.synchronize()
                got = recv[remote]
                stale = torch.isnan(got).any().item() or _rel_err(got, want_recv[remote]) > 0.1
                if skip:
                    assert stale, "skipping the flag waits still matched: the test cannot see the flags"
                    for reuse_skip in (False, True):
                        with pytest.raises(ValueError, match="must be closed and discarded"):
                            gfx950.qkv_gemm_all_to_all(xq, xs, wq, wsc, ws_, _skip_wait=reuse_skip)
                else:
                    assert not stale, f"with the flag waits: rel err {_rel_err(got, want_recv[remote])}"
            finally:
                ws_.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("skip", (False, True))
def test_qkv_gemm_all_to_all_rejects_used_skip_workspace(skip):
    workspace = SimpleNamespace(_skip_wait_used=True)
    with pytest.raises(ValueError, match="must be closed and discarded"):
        gfx950.qkv_gemm_all_to_all(None, None, None, None, workspace, _skip_wait=skip)


def test_qkv_gemm_all_to_all_rejects_skip_after_normal_call():
    with pytest.raises(ValueError, match="requires an unused workspace"):
        gfx950.qkv_gemm_all_to_all(None, None, None, None, SimpleNamespace(_normal_used=True), _skip_wait=True)


def test_qkv_gemm_all_to_all_rejects_closed_workspace():
    with pytest.raises(ValueError, match="workspace is closed"):
        gfx950.qkv_gemm_all_to_all(None, None, None, None, SimpleNamespace(_closed=True))


def test_qkv_gemm_all_to_all_rejects_skip_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    workspace = SimpleNamespace(_skip_wait_used=False)
    with pytest.raises(ValueError, match="_skip_wait cannot be captured"):
        gfx950.qkv_gemm_all_to_all(None, None, None, None, workspace, _skip_wait=True)
    assert not workspace._skip_wait_used


def test_qkv_gemm_all_to_all_invalid_skip_does_not_consume_workspace(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    workspace = SimpleNamespace(_skip_wait_used=False)
    with pytest.raises(ValueError, match="xq must be contiguous"):
        gfx950.qkv_gemm_all_to_all(*_validation_inputs("xq_dtype"), workspace, _skip_wait=True)
    assert not workspace._skip_wait_used


def _validation_inputs(case):
    xq = torch.empty((256, 512), dtype=torch.float8_e4m3fn, device="meta")
    xs = torch.empty(256, device="meta")
    wq = torch.empty((4096, 512), dtype=torch.float8_e4m3fn, device="meta")
    ws = torch.empty(4096, device="meta")
    variants = {
        "xq_stride": (xq.t().contiguous().t(), xs, wq, ws),
        "wq_stride": (xq, xs, wq.t().contiguous().t(), ws),
        "xq_slice": (torch.empty((256, 1024), dtype=xq.dtype, device="meta")[:, ::2], xs, wq, ws),
        "xs_stride": (xq, torch.empty(512, device="meta")[::2], wq, ws),
        "ws_stride": (xq, xs, wq, torch.empty(8192, device="meta")[::2]),
        "xq_dtype": (xq.to(torch.bfloat16), xs, wq, ws),
        "wq_dtype": (xq, xs, wq.to(torch.float8_e4m3fnuz), ws),
        "xs_dtype": (xq, xs.to(torch.bfloat16), wq, ws),
        "ws_dtype": (xq, xs, wq, ws.to(torch.bfloat16)),
        "xq_rank": (xq.flatten(), xs, wq, ws),
        "wq_rank": (xq, xs, wq.flatten(), ws),
        "xs_shape": (xq, xs[:, None], wq, ws),
        "ws_shape": (xq, xs, wq, ws[:-1]),
        "weight_shape": (xq, xs, wq[:-1], ws),
        "zero_rows": (xq[:0], xs[:0], wq, ws),
        "row_tail": (xq[:-1], xs[:-1], wq, ws),
        "capacity": (xq.repeat(3, 1), xs.repeat(3), wq, ws),
        "small_k": (xq[:, :256].contiguous(), xs, wq[:, :256].contiguous(), ws),
        "k_tail": (xq[:, :-1].contiguous(), xs, wq[:, :-1].contiguous(), ws),
        "device": (xq, xs, wq, ws),
    }
    return variants[case]


@pytest.mark.parametrize("case, message", [
    ("xq_stride", "xq must be contiguous"),
    ("wq_stride", "wq must be contiguous"),
    ("xq_slice", "xq must be contiguous"),
    ("xs_stride", "xs must be contiguous"),
    ("ws_stride", "ws must be contiguous"),
    ("xq_dtype", "xq must be contiguous"),
    ("wq_dtype", "wq must be contiguous"),
    ("xs_dtype", "xs must be contiguous"),
    ("ws_dtype", "ws must be contiguous"),
    ("xq_rank", "must be matrices"),
    ("wq_rank", "must be matrices"),
    ("xs_shape", "must be scale vectors"),
    ("ws_shape", "must be scale vectors"),
    ("weight_shape", "unsupported rows"),
    ("zero_rows", "unsupported rows"),
    ("row_tail", "unsupported rows"),
    ("capacity", "unsupported rows"),
    ("small_k", "unsupported rows"),
    ("k_tail", "unsupported rows"),
    ("device", "workspace CUDA device"),
])
def test_qkv_gemm_all_to_all_rejects_inputs(case, message):

    def unexpected_map(_):
        pytest.fail("invalid inputs reached tile-map preparation")

    workspace = SimpleNamespace(world=4, qkv_width=768, gate_width=256, group_width=1024, max_rows=512,
                                device=torch.device("cuda", 0), tile_map=unexpected_map)
    with pytest.raises(ValueError, match=message):
        gfx950.qkv_gemm_all_to_all(*_validation_inputs(case), workspace)


def test_qkv_gemm_all_to_all_cached_map_needs_no_collective(monkeypatch):
    workspace = gfx950.Workspace.__new__(gfx950.Workspace)
    cached = torch.empty(1, dtype=torch.int32)
    workspace._tile_maps = {256: cached}

    def unexpected_collective(*args, **kwargs):
        pytest.fail("cached map entered a collective")

    monkeypatch.setattr(gfx950.dist, "all_gather_object", unexpected_collective)
    assert workspace.tile_map(256) is cached


def test_qkv_gemm_all_to_all_uncached_map_rejects_capture(monkeypatch):
    workspace = gfx950.Workspace.__new__(gfx950.Workspace)
    workspace._tile_maps = {}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="eagerly on every rank before capture"):
        workspace.tile_map(256)
    assert not workspace._tile_maps


def _check_workspace_validation(workspace):
    n = workspace.world * workspace.group_width
    inputs = (torch.empty((256, 512), dtype=torch.float8_e4m3fn, device="cuda"), torch.empty(256, device="cuda"),
              torch.empty((n, 512), dtype=torch.float8_e4m3fn, device="cuda"), torch.empty(n, device="cuda"))
    with pytest.raises(ValueError, match="workspace CUDA device"):
        gfx950.qkv_gemm_all_to_all(inputs[0], torch.empty(256), inputs[2], inputs[3], workspace)
    for name in ("recv_buf", "gate_buf"):
        original = getattr(workspace, name)
        invalid = (original[:0], original[::2], original.view(1, -1), torch.empty_like(original, dtype=torch.float32),
                   torch.empty(original.shape, dtype=original.dtype))
        try:
            for tensor in invalid:
                setattr(workspace, name, tensor)
                with pytest.raises(ValueError, match=f"{name} must be contiguous BF16"):
                    gfx950.qkv_gemm_all_to_all(*inputs, workspace)
        finally:
            setattr(workspace, name, original)
    assert not workspace._tile_maps


def _row_agreement_worker(rank, world, port):
    _init(rank, world, port)
    workspace = gfx950.Workspace(512, 256, 256)
    try:
        _check_workspace_validation(workspace)
        with pytest.raises(ValueError, match="rows must match on every rank"):
            workspace.tile_map(256 if rank == 0 else 512)
        assert not workspace._tile_maps
        workspace.tile_map(256)
        cached = workspace._tile_maps[256]
        assert workspace.tile_map(256) is cached
        dist.barrier()
    finally:
        workspace.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("world", (4, 8))
def test_qkv_gemm_all_to_all_row_agreement(world):
    if _gpus() < world:
        pytest.skip(f"needs {world} gfx950 GPUs")
    _spawn(_row_agreement_worker, world)


@pytest.mark.parametrize("world", (4, 8))
def test_qkv_gemm_all_to_all_correctness(world):
    if _gpus() < world:
        pytest.skip(f"needs {world} gfx950 GPUs")
    _spawn(_correctness_worker, world)


@pytest.mark.parametrize("world", (4, 8))
def test_qkv_gemm_all_to_all_graph_replay(world):
    if _gpus() < world:
        pytest.skip(f"needs {world} gfx950 GPUs")
    _spawn(_graph_worker, world)


def test_qkv_gemm_all_to_all_needs_the_flags():
    if _gpus() < 4:
        pytest.skip("needs 4 gfx950 GPUs")
    _spawn(_skip_wait_worker, 4)
