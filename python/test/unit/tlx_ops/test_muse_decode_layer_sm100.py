"""``tlx.ops.muse_decode_layer`` (one persistent launch per Muse Spark decode layer, sm100): single-GPU checks with
synthetic weights on a single-GPU workspace (this one GPU stands in for all four ranks: its pushes fill every rank's
slot of its own plane)."""

import dataclasses
import re

import pytest
import torch

from triton._internal_testing import is_blackwell

requires_sm100 = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")


def _mk():
    from triton.tlx.ops.kernels.megakernel.muse_decode_layer import _shapes, sm100
    from triton.tlx.ops.kernels.megakernel.muse_decode_layer._sm100 import plan
    return sm100, plan, _shapes


def _internals():
    from triton.tlx.ops.kernels.megakernel.muse_decode_layer._sm100 import _runner, layer
    return _runner, layer


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32).clone()


class _Layer:
    """One synthetic layer on a single-GPU workspace."""

    def __init__(self, T, full=False, ctx=1024, seed=0, weights=None, ws=None, timeout_s=20.0):
        from triton.tlx import ops

        MK, _, S = _mk()
        self.shape = S.MuseDecodeLayerShape(T, ctx, full)
        self.w = S.weights(seed) if weights is None else weights
        self.ws = ops.muse_decode_layer_workspace(timeout_s=timeout_s) if ws is None else ws
        self.lw = ops.muse_decode_layer_weights(self.w, full=full, consts=S.CONSTS)
        self.x, self.stream, self.meta = S.inputs(self.shape, seed)
        self.layer = 9 if full else 10

    def launch(self, xo, so, _test=None, grid=None):
        MK, _, _ = _mk()
        m = self.meta
        meta = dict(pos=m["positions"], seq=m["seq_lens"], loc=m["cache_loc"], pt=m["page_table"], k_cache=m["k_cache"],
                    v_cache=m["v_cache"], cos_sin=m["cos_sin"])
        MK.launch(self.x, self.stream, xo, so, meta, self.lw, self.ws, self.layer, grid=grid, _test=_test)

    def run(self, _test=None, grid=None, check=True):
        xo, so = torch.empty_like(self.x), torch.empty_like(self.stream)
        self.launch(xo, so, _test, grid)
        torch.cuda.synchronize()
        if check:
            assert self.ws.error() == 0
        return xo, so


def test_plans_are_valid_and_validated():
    _, P, _ = _mk()
    for rows in P.WIDTHS:
        plan = P.plan_for("sm100", 4, rows)
        assert plan.rows == rows and plan.att_splits & (plan.att_splits - 1) == 0
    base = P.plan_for("sm100", 4, 4)
    for bad in (dict(att_splits=3), dict(att_splits=64), dict(att_splits=2), dict(rows=3), dict(world=8),
                dict(expert_ws=True, rows=1, tc_attention=False)):
        with pytest.raises(ValueError):
            dataclasses.replace(base, **bad)
    with pytest.raises(ValueError):
        P.plan_for("sm100", 4, 16)


def test_protocol_digests_must_agree():
    from triton.tlx.ops import InvalidInput

    R, _ = _internals()
    d = R.protocol_digest_of("kernel")
    R.check_protocol_agreement([d] * 4)
    assert R.protocol_digest_of("other kernel") != d
    with pytest.raises(InvalidInput, match=r"ranks \[2\]"):
        R.check_protocol_agreement([d, d, R.protocol_digest_of("other kernel"), d])


@requires_sm100
def test_rejects_bad_inputs():
    from triton.tlx import ops
    from triton.tlx.ops import InvalidInput

    MK, _, S = _mk()
    L = _Layer(2)
    m = L.meta
    call = dict(m)

    def run(x=L.x, stream=L.stream, **kw):
        return ops.muse_decode_layer(x, stream, L.lw, L.ws, kw.pop("layer", L.layer), **dict(call, **kw))

    with pytest.raises(InvalidInput, match="does not support"):
        run(x=torch.zeros(3, 8192, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(InvalidInput):
        run(stream=L.stream.to(torch.bfloat16))
    with pytest.raises(InvalidInput):
        run(stream=L.stream.t().contiguous().t())
    with pytest.raises(InvalidInput, match="layer"):
        run(layer=-1)
    with pytest.raises(InvalidInput, match="pt"):
        run(page_table=m["page_table"].t().contiguous().t())
    with pytest.raises(InvalidInput, match="k_cache"):
        run(k_cache=m["k_cache"].view(torch.uint8))
    with pytest.raises(InvalidInput, match="overlap"):
        run(out=L.x)
    w = dict(L.w, wo=L.w["wo"].t().contiguous().t())
    with pytest.raises(InvalidInput, match="wo"):
        ops.muse_decode_layer_weights(w, full=False, consts=S.CONSTS)
    with pytest.raises(InvalidInput, match="missing"):
        ops.muse_decode_layer_weights({k: v for k, v in L.w.items() if k != "g2a"}, full=False, consts=S.CONSTS)
    for grid in (MK.MIN_GRID.value - 1, MK.num_sms(0) + 1):
        with pytest.raises(InvalidInput, match="grid"):
            L.run(grid=grid)
    with pytest.raises(InvalidInput, match="test hooks"):
        L.run(_test=dict(nope=1))


@requires_sm100
@pytest.mark.parametrize("T", [2, 4])
def test_gate_waits_for_its_tiles(T):
    """The attention merge reads the qkvg GATE columns, so the head task must also wait for the gate tiles;
    otherwise the merge's gate can come from the previous launch's partials. Here the previous partials are garbage
    and the gate tiles are held back (``dly_gate``): the outputs must be bitwise those of a clean launch."""
    L = _Layer(T)

    def run(dly_gate=0):
        xo, so = L.run(_test=dict(dly_gate=dly_gate))
        return [_bits(t) for t in (xo, so, L.ws.qkv[:T], L.ws.y[:T])]

    ref = run()
    assert all(torch.equal(a, b) for a, b in zip(ref, run())), "clean launches differ"
    g = torch.Generator(device="cuda").manual_seed(1)
    for _ in range(3):
        L.ws.qkvp.normal_(generator=g)
        got = run(dly_gate=50)
        for name, a, b in zip(("x_out", "stream_out", "qkv", "y"), got, ref):
            assert torch.equal(a, b), f"{name} differs after a launch with stale qkvg partials and late gate tiles"


@requires_sm100
@pytest.mark.parametrize("T", [2, 4])
def test_down_groups_wait_for_h1_reset(T):
    """Regression: in the warp-specialized expert phase a CTA without gate/up tiles (identical routing of every row:
    8 distinct experts = 128 gate/up tiles on more CTAs) polled the marked H1 words of its down groups without
    acquiring the rows' F_QUANT, which the quant rows publish after zeroing those words, so it could take the
    previous launch's words. Here H1 holds marked garbage and the zeroing is held back (``dly_h1``): the outputs must
    be bitwise those of a clean launch."""
    _, _, S = _mk()
    w = S.weights(0)
    w["rbias"][:8] += 100.0  # every row routes to experts 0..7
    L = _Layer(T, weights=w)

    def run(dly_h1=0):
        xo, so = L.run(_test=dict(dly_h1=dly_h1))
        return [_bits(t) for t in (xo, so, L.ws.eo[:T * 8])]

    ref = run()
    assert torch.equal(L.ws.rid[:T * 8].view(T, 8).sort(1).values.cpu(), torch.arange(8).repeat(T, 1).int())
    assert all(torch.equal(a, b) for a, b in zip(ref, run())), "clean launches differ"
    g = torch.Generator(device="cuda").manual_seed(1)
    for _ in range(3):
        junk = (torch.randn(*L.ws.h1.shape, generator=g, device="cuda").to(torch.bfloat16).view(torch.int16).to(
            torch.int32) & 0xFFFF)
        L.ws.h1.view(torch.int32).copy_((junk[:, 0::2] | 0x10000))
        got = run(dly_h1=50)
        for name, a, b in zip(("x_out", "stream_out", "eo"), got, ref):
            assert torch.equal(a, b), f"{name} differs after a launch with stale marked H1 words and a late H1 reset"


# The bits each planted fault sets on this rank: a cross-rank receive that gives up also sets ERR_PEER (256) on every
# rank; the other give-ups reach the other ranks through Workspace.error() (test_error_reports_other_ranks).
_FAULT_BITS = {1: 2 | 256, 2: 2 | 256, 3: 4, 4: 8, 5: 16}


@requires_sm100
@pytest.mark.parametrize("fault", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("T", [1, 4])
def test_planted_fault_returns_an_error_and_reset_recovers(T, fault):
    """Planted faults: 1: source rank 1's attention-output push is dropped; 2: also its pooled and unpooler pushes, so
    several receives of a CTA miss their words one after another; 3: CTA 1 publishes none of its flags (a CTA that is
    not resident), so a dozen flag waits in a row miss their flags; 4: one word of a sum-of-squares exchange between
    the CTAs of a row is dropped; 5: the gate/up words of the first 64 intermediate columns are dropped, so the expert
    down groups' handoff waits miss them. The launch must return within about one deadline with the fault's bits set
    (every wait after the first give-up stops at its next check of the error word instead of running into its own
    deadline), later launches must be refused until reset(), and after reset() a clean launch must give the clean bits
    again."""
    import time

    from triton.tlx.ops import InvalidInput

    timeout_s = 0.2
    L = _Layer(T, timeout_s=timeout_s)
    ref = [_bits(t) for t in L.run()]
    L.run(_test=dict(fault=fault), check=False)  # compile the faulty specialization off the clock
    L.ws.error()
    L.ws.reset()
    t0 = time.monotonic()
    L.run(_test=dict(fault=fault), check=False)
    took = time.monotonic() - t0
    err = L.ws.error()
    assert err & _FAULT_BITS[fault] == _FAULT_BITS[fault], f"error word {err:#x}"
    assert took < 1.5 * timeout_s, f"the faulty launch took {took:.3f} s (deadline {timeout_s} s)"
    with pytest.raises(InvalidInput, match="reset"):
        L.run()
    L.ws.reset()
    assert L.ws.error() == 0
    got = [_bits(t) for t in L.run()]
    assert all(torch.equal(a, b) for a, b in zip(got, ref)), "a clean launch after reset() differs"


@requires_sm100
def test_error_reports_other_ranks():
    """``error()`` adds the peer bit when another rank's error word is non-zero (a rank whose flag wait, sum-of-squares
    exchange or expert handoff gave up pushes undefined partials to every rank), and the workspace then refuses to
    launch until reset()."""
    from triton.tlx.ops import InvalidInput

    L = _Layer(1)
    L.run()
    other = torch.zeros(1, dtype=torch.int32, device="cuda")
    L.ws._peer_err = [torch.zeros_like(other), other]
    assert L.ws.error() == 0
    other.fill_(8)
    assert L.ws.error() == 256
    with pytest.raises(InvalidInput, match="reset"):
        L.run()
    other.zero_()
    L.ws.reset()
    L.run()


def test_default_barrier_rewrite():
    """The PTX rewrite of the warp-specialized builds: the default partition's non-aligned CTA barriers become
    ``bar.sync 0, 256`` whatever the spacing; other barriers, non-warp-specialized builds and other kernels are left
    alone; a warp-specialized build without any default-partition barrier raises instead of passing silently."""
    R, _ = _internals()
    head = ".visible .entry _mono_layer_kernel(\n.param .u64 a\n)\n{\nsetmaxnreg.inc.sync.aligned.u32 240;\n"
    body = ("barrier.sync \t0, 256;\n@%p1 barrier.sync 0,256;\nbarrier.cta.sync  0 , 256 ;\nbarrier.sync \t1, 64;\n"
            "barrier.sync.aligned 0, 256;\nbar.sync \t0;\n")
    out = R._align_default_barriers(head + body)
    assert not R._DEFAULT_BARRIER.search(out)
    assert out.count("bar.sync \t0, 256;") == 3 and "@%p1 bar.sync \t0, 256;" in out
    assert "barrier.sync \t1, 64;" in out and "barrier.sync.aligned 0, 256;" in out and "bar.sync \t0;" in out
    plain = head.replace("setmaxnreg.inc.sync.aligned.u32 240;\n", "") + body
    assert R._align_default_barriers(plain) == plain
    other = (head + body).replace("_mono_layer_kernel", "other_kernel")
    assert R._align_default_barriers(other) == other
    with pytest.raises(RuntimeError, match="default-partition"):
        R._align_default_barriers(head + "barrier.sync \t1, 64;\n")


@requires_sm100
def test_compiled_builds_and_launch_leave_the_global_hook_alone():
    """T = 1 runs 8 warps without warp specialization; T >= 2 runs 12 warps (8 compute warps, a TMA and an MMA warp,
    padded to whole warp groups) with a warp-specialized expert phase whose default-partition CTA barriers are all
    aligned (no non-aligned ``barrier.sync 0, 256`` left). Launching does not leave anything in Triton's global
    compile-stage hook."""
    from triton import knobs

    R, _ = _internals()
    assert knobs.runtime.add_stages_inspection_hook is None
    for T, warps in ((1, 8), (2, 12)):
        _Layer(T).run()
        assert knobs.runtime.add_stages_inspection_hook is None
        builds = [k for key, (k, _) in R._COMPILED.items() if dict(key[2])["T"] == T]
        assert builds
        for k in builds:
            ptx = k.asm["ptx"]
            assert re.search(rf"\.reqntid\s+{warps * 32}\b", ptx)
            assert bool(R._WS_BUILD.search(ptx)) == (T > 1)
            assert not R._DEFAULT_BARRIER.search(ptx)
            if T > 1:
                assert len(R._ALIGNED_DEFAULT_BARRIER.findall(ptx)) > 100


@requires_sm100
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("where,experts", [("rbias", (5, 77, 200)), ("rbias", tuple(range(256))), ("wr", (5, 77, 200))])
def test_nan_router_scores_pick_distinct_experts(T, where, experts):
    """NaN biased router scores rank above every number, as torch.topk orders them: each row's 8 expert ids are
    distinct with the NaN experts first (lowest id first), and the launch completes without an error (duplicate ids
    would leave expert slots unfilled and run the finalize into its deadline). NaN router biases leave the scores and
    so the outputs finite; NaN router weight rows make the scores NaN, which must reach the routing weights and the
    outputs."""
    _, _, S = _mk()
    w = dict(S.weights(0))
    w[where] = w[where].clone()
    w[where][list(experts)] = float("nan")
    L = _Layer(T, weights=w)
    xo, so = L.run()
    for row in L.ws.rid[:T * 8].view(T, 8).tolist():
        assert len(set(row)) == 8, row
        assert row[:min(8, len(experts))] == sorted(experts)[:8], row
    if where == "rbias":
        assert torch.isfinite(so).all() and torch.isfinite(xo.float()).all()
    else:
        assert torch.isnan(L.ws.rwt[:T * 8]).all()
        assert torch.isnan(so).all() and torch.isnan(xo.float()).all()


@requires_sm100
def test_graph_replays_need_no_host_state():
    """A CUDA graph of launches of two widths and both layer kinds on one workspace, replayed with jittered host gaps:
    the launch counter advances on the device, so every replay gives the eager bits and the counter counts every
    launch."""
    import random
    import time

    _, _, S = _mk()
    w = S.weights(0)
    a = _Layer(2, full=False, weights=w)
    b = _Layer(4, full=True, weights=w, ws=a.ws)
    outs = [(torch.empty_like(L.x), torch.empty_like(L.stream)) for L in (a, b, a)]

    def step():
        for L, (xo, so) in zip((a, b, a), outs):
            L.launch(xo, so)

    step()
    torch.cuda.synchronize()
    ref = [[_bits(t) for t in o] for o in outs]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    _, LY = _internals()
    start = int(a.ws.epoch.item()) >> LY.LAUNCH_SHIFT.value
    rng = random.Random(0)
    for i in range(24):
        for o in outs:
            o[0].zero_()
            o[1].zero_()
        graph.replay()
        if i % 3 == 0:
            time.sleep(rng.random() * 0.002)
        torch.cuda.synchronize()
        assert a.ws.error() == 0
        for got, want in zip(outs, ref):
            assert all(torch.equal(_bits(g), r) for g, r in zip(got, want)), f"replay {i} differs"
    assert int(a.ws.epoch.item()) >> LY.LAUNCH_SHIFT.value == start + 24 * 3


@requires_sm100
def test_launch_counter_wraps():
    """Launches across the wrap of the 31-bit tag (the counter preset just below it), alternating the grid size, give
    the same bits and no error: the tag skips 0, the value of a cleared flag, and every launch advances the counter by
    exactly one launch whatever its grid."""
    MK, _, _ = _mk()
    _, LY = _internals()
    L = _Layer(2)
    grids = (None, MK.MIN_GRID.value)
    ref = {g: [_bits(t) for t in L.run(grid=g)] for g in grids}
    start = 2 * 0x7FFFFFFF - 2
    L.ws.epoch.fill_(start << LY.LAUNCH_SHIFT.value)
    for i in range(4):
        got = [_bits(t) for t in L.run(grid=grids[i % 2])]
        assert all(torch.equal(a, b) for a, b in zip(got, ref[grids[i % 2]]))
    assert int(L.ws.epoch.item()) == (start + 4) << LY.LAUNCH_SHIFT.value


def _cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-300))


def _rms(x, eps):
    return torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def _boundary(x, s, a, b, w, post_eps, pre_eps):
    """Post-norm of the branch x, gated residual a s + b bf16(x r1), pre-norm of the new stream times w."""
    new = a * s + b * (x * _rms(x, post_eps)).to(torch.bfloat16).float()
    out = new * _rms(new, pre_eps) * w
    return new, out


def _e2m1(codes):
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=codes.device)
    lo, hi = lut[(codes & 15).long()], lut[(codes >> 4).long()]
    return torch.stack([lo, hi], -1).flatten(-2)


@requires_sm100
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_stages_match_an_unfused_reference(T, full):
    """Every stage of one launch against an unfused PyTorch reference (FP32 math, the kernel's roundings) computed from
    the kernel's own input to that stage, so a routing or rounding difference upstream does not propagate. On one GPU
    each exchange sums four copies of this rank's partial. Tolerances: cosine >= 0.9999 for the dense stages and the
    boundaries, >= 0.999 for the FP8 q / attention stages; the routing must pick the same experts; the expert rows
    equal ``moe_nvfp4`` on the same quantized rows bitwise."""
    _, _, S = _mk()
    L = _Layer(T, full=full)
    xo, so = L.run()
    ws, w, m, c = L.ws, {k: v.float() for k, v in L.w.items() if v.is_floating_point()}, L.meta, S.CONSTS
    f = lambda t: t[:T].float()  # noqa: E731
    D, HQ, HK = 64, 32, 4
    # qkv + gate projection
    qkv = (L.x.float() @ w["wqkv"].T).to(torch.bfloat16)
    assert _cos(qkv, ws.qkv[:T]) > 0.9999
    # head norm (+ RoPE), FP8 q and the new K / V cache rows
    q = f(ws.qkv)[:, :HQ * D].view(T, HQ, D)
    k = f(ws.qkv)[:, HQ * D:HQ * D + HK * D].view(T, HK, D)
    v = f(ws.qkv)[:, HQ * D + HK * D:HQ * D + 2 * HK * D]

    def head(x):
        x = (x * _rms(x, c["qk_eps"])).to(torch.bfloat16).float()
        if full:
            return x
        cs = m["cos_sin"][m["positions"][:T]]
        cos, sin = cs[:, None, :D // 2], cs[:, None, D // 2:]
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack([a * cos - b * sin, b * cos + a * sin], -1).flatten(-2).to(torch.bfloat16).float()

    loc = m["cache_loc"][:T]
    assert _cos(head(q).clamp_min(-448).to(torch.float8_e4m3fn).float(), f(ws.q8)) > 0.999
    assert _cos(head(k).to(torch.float8_e4m3fn).float(), m["k_cache"][loc].float()) > 0.999
    assert torch.equal(v.to(torch.float8_e4m3fn).view(torch.uint8), m["v_cache"][loc].view(torch.uint8))
    # split-KV paged attention over the window (base-2 softmax with the folded scale)
    att = torch.empty(T, HQ, D, device="cuda")
    for t in range(T):
        n = int(m["seq_lens"][t])
        lo = 0 if full else max(n - 2048, 0)
        keys = torch.arange(lo, n, device="cuda")
        slots = m["page_table"][t, keys // 64].long() * 64 + keys % 64
        kk = m["k_cache"][slots].float().view(-1, HK, D)
        vv = m["v_cache"][slots].float().view(-1, HK, D)
        qq = f(ws.q8)[t].view(HK, HQ // HK, D)
        s = torch.einsum("hgd,khd->hgk", qq, kk) * c["qk_scale"]
        p = torch.exp2(s - s.amax(-1, keepdim=True))
        att[t] = (torch.einsum("hgk,khd->hgd", p, vv) / p.sum(-1, keepdim=True)).reshape(HQ, D)
    assert _cos(att.to(torch.bfloat16), ws.att_o[:T].view(T, HQ, D)) > 0.999
    # output norm x sigmoid(gate), o_proj (four equal partials summed)
    o = f(ws.att_o).view(T, HQ, D)
    gate = f(ws.qkv)[:, HQ * D + 2 * HK * D:].view(T, HQ, D)
    y = (o * _rms(o, c["qk_eps"]) * torch.sigmoid(gate)).to(torch.bfloat16).view(T, -1)
    assert _cos(y, ws.y[:T]) > 0.9999
    attn_out = 4 * (f(ws.y) @ w["wo"].T).to(torch.bfloat16).float()
    assert _cos(attn_out, ws.unp[:T]) > 0.9999
    # attention boundary
    smid, xf = _boundary(f(ws.unp), L.stream, w["a1"], w["b1"], w["pre1"], c["post_eps"], c["pre_eps"])
    assert _cos(smid, ws.smid[:T]) > 0.99999 and _cos(xf, ws.rin[:T]) > 0.99999
    assert _cos(xf.to(torch.bfloat16), ws.xf[:T]) > 0.9999
    # pooler (this rank's rows, gathered from four equal ranks), FP32 router, top-8
    p = (f(ws.xf) @ w["wp"].T).to(torch.bfloat16)
    assert _cos(p.repeat(1, 4), ws.pooled[:T]) > 0.9999
    assert _cos(f(ws.rin) @ w["wr"].T, ws.logits[:T]) > 0.99999
    scores = torch.sigmoid(f(ws.logits) * c["router_mult"])
    ids = (scores + w["rbias"]).topk(8, -1).indices
    rid = ws.rid[:8 * T].view(T, 8).long()
    assert torch.equal(ids.sort(-1).values, rid.sort(-1).values), "the kernel picked different experts"
    rw = scores.gather(1, rid)
    rw = rw / (rw.sum(-1, keepdim=True) + c["route_eps"])
    torch.testing.assert_close(ws.rwt[:8 * T].view(T, 8), rw.to(torch.bfloat16).float(), rtol=1e-2, atol=1e-4)
    # pre-expert norm + per-token NVFP4 quantization of the pooled row
    xp = f(ws.pooled)
    vn = (xp * _rms(xp, c["pre_eps"]) * w["pew"]).to(torch.bfloat16).float()
    torch.testing.assert_close(ws.pts[:T], vn.abs().amax(-1) / (448 * 6), rtol=1e-6, atol=0)
    deq = (_e2m1(ws.xq[:T]).view(T, -1, 16) * ws.xs[:T].view(torch.float8_e4m3fn).float()[..., None]).view(T, -1)
    assert _cos(deq * ws.pts[:T, None], vn) > 0.99
    # experts: moe_nvfp4 on the same quantized rows and this rank's slices gives the same partial slot rows
    from triton.tlx.ops.kernels.moe_nvfp4.sm100 import moe_nvfp4

    packed = (rid.int() << 16) | (ws.rwt[:8 * T].view(T, 8).to(torch.bfloat16).view(torch.int16).int() & 0xFFFF)
    out, _, row = moe_nvfp4(ws.xq[:T], ws.xs[:T].view(torch.float8_e4m3fn), ws.pts[:T], packed, L.w["w13"], L.w["s13"],
                            L.w["w2"], L.w["s2"], L.w["g1a"], L.w["g1c"], L.w["g2a"])
    assert torch.equal(out[row.long()].view(torch.int16), ws.eo[:8 * T].view(torch.int16))
    # finalize: four equal partials summed, post-expert norm x routing weight, slot-order sum
    xr = 4 * ws.eo[:8 * T].float().view(T, 8, -1) * w["postw"]
    comb = (xr * torch.rsqrt((xr * xr).mean(-1, keepdim=True) + c["fin_eps"]) * f(ws.rwt.view(-1, 8))[..., None]).sum(1)
    assert _cos(comb.to(torch.bfloat16), ws.comb[:T]) > 0.9999
    # unpooler (this rank's rows, gathered from four equal ranks) and the FFN boundary
    u = (f(ws.comb) @ w["wu"].T).to(torch.bfloat16).float()
    assert _cos(u.repeat(1, 4), ws.unp[8:8 + T]) > 0.9999
    branch = (ws.unp[8:8 + T].float() * w["postw2"]).to(torch.bfloat16).float()
    new, nxt = _boundary(branch, f(ws.smid), w["a2"], w["b2"], w["nextw"], c["post_eps"], c["pre_eps"])
    assert _cos(new, so) > 0.99999 and _cos(nxt.to(torch.bfloat16), xo) > 0.9999
