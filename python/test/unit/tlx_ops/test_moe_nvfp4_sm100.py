"""Correctness of tlx.ops moe_nvfp4 (sm100) against a torch reference of TensorRT-LLM's per-token
NVFP4 MoE on weights prepared as for FlashInfer's TensorRT-LLM MoE."""
import pytest
import torch
import triton
import triton.language as tl

import triton.tlx.ops as tlx_ops
from triton._internal_testing import is_blackwell
from triton.tlx.ops import InvalidInput, UnsupportedOp, moe_nvfp4
from triton.tlx.ops._catalog import CATALOG, impl_for
from triton.tlx.ops.kernels.moe_nvfp4 import sm100 as K
from triton.tlx.ops.kernels.moe_nvfp4._shapes import SYNTHETIC, inputs, label

pytestmark = pytest.mark.skipif(not is_blackwell(), reason="Need Blackwell")
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def ref_codes(v):
    m = v.abs()
    code = sum(c.to(torch.int32) for c in (m > 0.25, m >= 0.75, m > 1.25, m >= 1.75, m > 2.5, m >= 3.5, m > 5.0))
    return torch.where(v < 0, code | 8, code)


def ref_quant_rows(x, gs):
    """x (R, C) with one global scale per row (``gs`` (R, )) -> codes (R, C) int32, scales E4M3 (R, C/16)."""
    R, C = x.shape
    xb = x.float().reshape(R, C // 16, 16)
    sf = (xb.abs().amax(-1) / 6.0 * gs[:, None]).to(torch.float8_e4m3fn)
    sf32 = sf.float()
    inv = torch.where(sf32 > 0, gs[:, None] / sf32, torch.zeros_like(sf32))
    return ref_codes(xb * inv[..., None]).reshape(R, C), sf


def ref_dequant_rows(codes, sf, gs):
    R, C = codes.shape
    return (E2M1.to(codes.device)[codes].reshape(R, C // 16, 16) * sf.float()[..., None] / gs[:, None, None]).reshape(
        R, C)


def pack(codes):
    c = codes.to(torch.uint8)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def per_token_quant(x):
    """Per-token NVFP4 (row amax / (448 * 6) is the row's scale) -> codes, linear scales, row scales."""
    pts = x.float().abs().amax(1) / (448.0 * 6.0)
    gs = torch.where(pts > 0, 1.0 / pts, torch.zeros_like(pts))
    codes, sf = ref_quant_rows(x, gs)
    return codes, sf, pts


def shuffle32(R):
    """Row p of a TensorRT-LLM shuffled matrix (epilogue tile 128) holds original row ``shuffle32(R)[p]``."""
    p = torch.arange(R)
    return (p // 32) * 32 + 4 * (p % 8) + (p % 32) // 8


def routed_prepare_weights(w13_codes, w13_sf, w2_codes, w2_sf):
    """The preparation of ``[w1; w3]`` NVFP4 experts for FlashInfer's TensorRT-LLM MoE: ``[w3, w1]`` order, gate and
    up rows interleaved (up first), rows shuffled in 32-row blocks, scales shuffled the same way and 128x4-interleaved.
    Returns packed weights and E4M3 scales shaped like the checkpoint tensors."""
    E, two_i, _ = w13_codes.shape
    I = two_i // 2
    q = shuffle32(two_i)
    perm13 = torch.where(q % 2 == 0, I + q // 2, q // 2).to(w13_codes.device)
    perm2 = shuffle32(w2_codes.shape[1]).to(w2_codes.device)
    out = []
    for codes, sf, perm in ((w13_codes, w13_sf, perm13), (w2_codes, w2_sf, perm2)):
        c = pack(codes.reshape(-1, codes.shape[-1])).reshape(E, codes.shape[1], -1)[:, perm]
        s = K.swizzle_scales(sf[:, perm].reshape(-1, sf.shape[-1])).reshape(sf.shape)
        out += [c.contiguous(), s]
    return out


def pack_routing(ids, w):
    return (ids << 16) | (w.view(torch.int16).to(torch.int32) & 0xFFFF)


def make_routed_case(T, E_total, E, start, topk, Kd, I, gen, local_first=True):
    """FlashInfer keyword arguments of one call and the reference data. The hidden size is ``Kd`` (also the down
    GEMM's output width)."""
    dev = "cuda"
    w13 = torch.randn(E, 2 * I, Kd, device=dev, generator=gen) * 0.02
    w2 = torch.randn(E, Kd, I, device=dev, generator=gen) * 0.02
    # Separate global scales for the gate and up halves, as in per-token NVFP4 checkpoints.
    gs_g = 448.0 * 6.0 / w13[:, :I].abs().amax(dim=(1, 2))
    gs_u = 448.0 * 6.0 / w13[:, I:].abs().amax(dim=(1, 2)) * 0.5
    gs_2 = 448.0 * 6.0 / w2.abs().amax(dim=(1, 2))
    rowgs = lambda g, n: g[:, None].expand(E, n).reshape(-1)  # noqa: E731
    w13_gs = torch.cat([rowgs(gs_g, I).reshape(E, I), rowgs(gs_u, I).reshape(E, I)], 1).reshape(-1)
    c13, s13 = ref_quant_rows(w13.reshape(E * 2 * I, Kd), w13_gs)
    c2, s2 = ref_quant_rows(w2.reshape(E * Kd, I), rowgs(gs_2, Kd))
    deq13 = ref_dequant_rows(c13, s13, w13_gs).reshape(E, 2 * I, Kd)
    deq2 = ref_dequant_rows(c2, s2, rowgs(gs_2, Kd)).reshape(E, Kd, I)
    w13t, s13t, w2t, s2t = routed_prepare_weights(c13.reshape(E, 2 * I, Kd), s13.reshape(E, 2 * I, -1),
                                                  c2.reshape(E, Kd, I), s2.reshape(E, Kd, -1))
    x = (torch.randn(T, Kd, device=dev, generator=gen) * 2).to(torch.bfloat16)
    xc, xs, pts = per_token_quant(x)
    ids = torch.rand(T, E_total, device=dev, generator=gen).argsort(1)[:, :topk].to(torch.int32)
    if local_first:
        ids[:, 0] = start + torch.arange(T, device=dev) % E
    w = torch.rand(T, topk, device=dev, generator=gen)
    w = (w / w.sum(1, keepdim=True)).to(torch.bfloat16)
    kwargs = dict(topk_ids=pack_routing(ids, w), hidden_states=pack(xc), hidden_states_scale=xs, per_token_scale=pts,
                  gemm1_weights=w13t, gemm1_weights_scale=s13t, gemm2_weights=w2t, gemm2_weights_scale=s2t,
                  output1_scale_scalar=(1.0 / gs_u).float(), output1_scale_gate_scalar=(1.0 / gs_g).float(),
                  output2_scale_scalar=(1.0 / gs_2).float(), num_experts=E_total, top_k=topk, intermediate_size=I,
                  local_expert_offset=start, local_num_experts=E, routed_scaling_factor=1.0, routing_method_type=1,
                  do_finalize=False)
    ref = dict(xh=ref_dequant_rows(xc, xs, torch.where(pts > 0, 1.0 / pts, torch.zeros_like(pts))), deq13=deq13,
               deq2=deq2, w=w, ids=ids)
    return kwargs, ref


def kernel(kw, **extra):
    """The architecture function with the kwargs of a public call."""
    return K.moe_nvfp4(kw["hidden_states"], kw["hidden_states_scale"], kw["per_token_scale"], kw["topk_ids"],
                       kw["gemm1_weights"], kw["gemm1_weights_scale"], kw["gemm2_weights"], kw["gemm2_weights_scale"],
                       kw["output1_scale_scalar"], kw["output1_scale_gate_scalar"], kw["output2_scale_scalar"],
                       local_expert_offset=kw["local_expert_offset"], num_experts=kw["num_experts"], **extra)


def routed_reference_rows(ref, start, E, I):
    """Expected expert rows ``(T, k, H)`` (zero off this rank): GEMM1, BF16 silu(gate) * up, per-row NVFP4, GEMM2."""
    ids = ref["ids"]
    T, topk = ids.shape
    rows = torch.zeros(T, topk, ref["deq2"].shape[1], dtype=torch.bfloat16, device=ids.device)
    for e in range(E):
        t, j = torch.nonzero(ids - start == e, as_tuple=True)
        if t.numel() == 0:
            continue
        gu = ref["xh"][t] @ ref["deq13"][e].T
        h = (torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]).to(torch.bfloat16)
        hc, hs, hts = per_token_quant(h)
        hq = ref_dequant_rows(hc, hs, torch.where(hts > 0, 1.0 / hts, torch.zeros_like(hts)))
        rows[t, j] = (hq @ ref["deq2"][e].T).to(torch.bfloat16)
    return rows


def check_routed_rows(out, ew, e2p, ref, start, E, I):
    ids = ref["ids"]
    T, topk = ids.shape
    local = ((ids >= start) & (ids < start + E)).reshape(-1)
    assert e2p.shape == (T * topk, ) and e2p.dtype == torch.int32
    assert torch.equal(e2p >= 0, local)
    assert torch.equal(ew, ref["w"])
    used = e2p[local].long()
    if used.numel() == 0:
        return
    assert used.unique().numel() == used.numel() and int(used.max()) < out.shape[0]
    got = out[used].float()
    want = routed_reference_rows(ref, start, E, I).reshape(T * topk, -1)[local].float()
    err = (got - want).abs()
    scale = want.abs().mean().clamp(min=1e-6)
    # A one-ulp difference in the BF16 intermediate can flip one FP4 code; allow that, not more.
    assert err.mean() / scale < 2e-2, (err.mean().item(), scale.item())
    assert (err > 0.25 * want.abs().max()).float().mean() < 1e-3


def same_rows(a, b):
    """Two results map the same slots and give bitwise equal rows and routing weights."""
    local = b[2] >= 0
    assert torch.equal(a[2], b[2]) and torch.equal(a[1], b[1])
    assert torch.equal(a[0][a[2][local].long()], b[0][b[2][local].long()])


SMALL = dict(E_total=32, E=8, start=8, topk=8, Kd=1024, I=512)


@pytest.mark.parametrize("T", [1, 3, 8, 40, 64, 200])
@pytest.mark.parametrize("block_n", [None, 8, 16, 32, 64])
def test_moe_nvfp4(T, block_n):
    E_total, E, start, topk, Kd, I = SMALL.values()
    if block_n and block_n * max(16, triton.next_power_of_2(T * topk)) > 32768:
        pytest.skip("too many rows x slots for the routing program")
    kw, ref = make_routed_case(T, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(T))
    out, ew, e2p = kernel(kw, block_n=block_n)
    check_routed_rows(out, ew, e2p, ref, start, E, I)


@pytest.mark.parametrize("T", [1, 64])
def test_moe_nvfp4_serving_shape(T):
    """A 256-expert top-8 shape (K = I = 4096, 64 experts per rank; 8 of them built here), through the public op."""
    E_total, E, start, topk, Kd, I = 256, 8, 64, 8, 4096, 4096
    kw, ref = make_routed_case(T, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(100 + T))
    out, ew, e2p = moe_nvfp4(**kw)
    check_routed_rows(out, ew, e2p, ref, start, E, I)


@pytest.mark.parametrize("Kd, I", [(1536, 512), (3072, 1024), (7168, 512)])
def test_moe_nvfp4_hidden_size_not_power_of_two(Kd, I):
    """Hidden sizes that are multiples of 512 but not powers of two (the routing kernel's column slices are padded)."""
    E_total, E, start, topk = 32, 8, 8, 8
    kw, ref = make_routed_case(8, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(Kd + I))
    out, ew, e2p = moe_nvfp4(**kw)
    check_routed_rows(out, ew, e2p, ref, start, E, I)


def test_moe_nvfp4_no_local_slots():
    E_total, E, start, topk, Kd, I = SMALL.values()
    kw, ref = make_routed_case(4, E_total, E, start, topk, Kd, I,
                               torch.Generator(device="cuda").manual_seed(3), local_first=False)
    ids = ref["ids"]
    ids = torch.where((ids >= start) & (ids < start + E), ids + E, ids)
    kw["topk_ids"] = pack_routing(ids, ref["w"])
    out, ew, e2p = moe_nvfp4(**kw)
    assert torch.all(e2p == -1) and torch.equal(ew, ref["w"])


def expected_rows_of_slots(ids, start, E, bn):
    """The row map the routing documents, computed from unpacked ids: local experts in ascending order, each one's
    slots in slot order, padded to whole N tiles of ``bn`` rows; -1 for slots of other ranks."""
    flat = ids.reshape(-1).tolist()
    out, row = [-1] * len(flat), 0
    for e in range(start, start + E):
        mine = [i for i, v in enumerate(flat) if v == e]
        for k, i in enumerate(mine):
            out[i] = row + k
        row += -(-len(mine) // bn) * bn
    return torch.tensor(out, dtype=torch.int32, device=ids.device)


@pytest.mark.parametrize("T, block_n", [(1, 8), (8, 16), (40, 8), (64, 32)])
def test_packed_routing_decodes_ids_like_unpacked(T, block_n):
    """Packed-only routing gives the layout the separate id tensor gave: the row map equals the one computed from the
    unpacked ids, and the expert rows do not depend on the weight halves (negated weights set the sign bit of the low
    half, zero weights clear it; ids up to 255 fill the high half)."""
    E_total, E, start, topk, Kd, I = 256, 16, 240, 8, 1024, 512
    kw, ref = make_routed_case(T, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(40 + T))
    got = kernel(kw, block_n=block_n)
    assert torch.equal(got[2], expected_rows_of_slots(ref["ids"], start, E, block_n))
    check_routed_rows(*got, ref, start, E, I)
    for w in (-ref["w"], torch.zeros_like(ref["w"])):
        other = kernel(dict(kw, topk_ids=pack_routing(ref["ids"], w)), block_n=block_n)
        assert torch.equal(other[1], w) and torch.equal(other[2], got[2])
        local = got[2] >= 0
        assert torch.equal(other[0][got[2][local].long()], got[0][got[2][local].long()])


@pytest.mark.parametrize("T", [1, 40])
def test_moe_nvfp4_graph_replay_with_new_inputs(T):
    """Back-to-back replays of captured calls (programmatic dependent launches, per-tile counters reset by the routing
    kernel) give the eager results for new inputs written between replays."""
    E_total, E, start, topk, Kd, I = SMALL.values()
    kw, _ = make_routed_case(T, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(7))
    run = lambda: moe_nvfp4(**kw)  # noqa: E731
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(2):
            run()
        outs = run()
    for i in range(3):
        new, _ = make_routed_case(T, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(20 + i))
        for name in ("topk_ids", "hidden_states", "hidden_states_scale", "per_token_scale"):
            kw[name].copy_(new[name])
        graph.replay()
        torch.cuda.synchronize()
        same_rows(outs, run())


@triton.jit
def _hold_sms(flag_ptr, started_ptr):
    tl.atomic_add(started_ptr, 1, sem="relaxed", scope="gpu")
    while tl.atomic_add(flag_ptr, 0, sem="relaxed", scope="gpu") == 0:
        pass


@triton.jit
def _set_flag(flag_ptr):
    tl.store(flag_ptr, 1)


@pytest.mark.parametrize("held", [16, 147])
@pytest.mark.parametrize("graph", [False, True])
def test_moe_nvfp4_progress_with_sms_held(held, graph, monkeypatch):
    """Forward progress when only some of the persistent grid can be resident: a kernel on another stream holds
    ``held`` SMs until a flag that is set only after the MoE call (on the MoE's stream). The cross-CTA waits must not
    need every CTA resident; with the debug spin limit a deadlock traps instead of hanging."""
    if held >= torch.cuda.get_device_properties(0).multi_processor_count:
        pytest.skip("needs more SMs")
    monkeypatch.setattr(K, "_SPIN_LIMIT", 2_000_000)
    E_total, E, start, topk, Kd, I, T = 256, 16, 64, 8, 4096, 4096, 8
    kw, _ = make_routed_case(T, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(9))
    run = lambda: moe_nvfp4(**kw)  # noqa: E731
    want = run()
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    started = torch.zeros(1, dtype=torch.int32, device="cuda")
    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    # Nothing may allocate or load a kernel while the holders spin (either can synchronize the device): warm up.
    with torch.cuda.stream(sa):
        run()
        torch.cuda._sleep(1000)
        _set_flag[(1, )](started)
    with torch.cuda.stream(sb):
        _hold_sms[(1, )](started, started, num_warps=1)
    torch.cuda.synchronize()
    started.zero_()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=sa):
            outs = run()
    torch.cuda.synchronize()
    with torch.cuda.stream(sb):
        _hold_sms[(held, )](flag, started, num_warps=1)
    with torch.cuda.stream(sa):
        torch.cuda._sleep(20_000_000)
        if graph:
            g.replay()
        else:
            outs = run()
        _set_flag[(1, )](flag)
    torch.cuda.synchronize()
    assert int(started.item()) == held
    same_rows(outs, want)


def test_public_op_matches_the_kernel():
    """The public op with FlashInfer's keyword arguments returns a list of FlashInfer's three tensors, the kernel's
    bits; a flat hidden_states_scale and enable_pdl=False give the same bits."""
    E_total, E, start, topk, Kd, I = SMALL.values()
    kw, _ = make_routed_case(12, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(11))
    got = moe_nvfp4(**kw)
    assert isinstance(got, list) and len(got) == 3
    assert got[0].dtype == torch.bfloat16 and got[0].shape[1] == Kd and got[1].dtype == torch.bfloat16
    same_rows(got, kernel(kw))
    same_rows(moe_nvfp4(**dict(kw, hidden_states_scale=kw["hidden_states_scale"].reshape(-1))), got)
    same_rows(moe_nvfp4(**kw, enable_pdl=False, tune_max_num_tokens=64), got)
    # Options of a routing that pre-computed routing does not run, as FlashInfer ignores them.
    ignored = dict(routing_method_type=2, n_group=8, topk_group=4, routed_scaling_factor=2.5)
    same_rows(moe_nvfp4(**dict(kw, **ignored)), got)


@pytest.mark.parametrize("shape", SYNTHETIC, ids=label)
def test_shape_suite_inputs(shape):
    """``_shapes.inputs`` builds a valid call: every local slot gets a row, rows are finite."""
    out, ew, e2p = moe_nvfp4(**inputs(shape, seed=1))
    ids = inputs(shape, seed=1)["topk_ids"] >> 16
    local = ((ids >= shape.expert_start) & (ids < shape.expert_start + shape.local_experts)).reshape(-1)
    assert torch.equal(e2p >= 0, local) and ew.shape == (shape.tokens, shape.topk)
    assert torch.isfinite(out[e2p[local].long()].float()).all()


def _invalid_cases(kw):
    T, big = kw["hidden_states"].shape[0], 2049
    return {
        "unpacked tuple":
        dict(topk_ids=(kw["topk_ids"] >> 16, kw["topk_ids"].float())),
        "int64 routing":
        dict(topk_ids=kw["topk_ids"].long()),
        "routing_bias":
        dict(routing_bias=torch.zeros(32, device="cuda")),
        "gemm1_bias":
        dict(gemm1_bias=torch.zeros(8, 1024, device="cuda")),
        "gemm2_bias":
        dict(gemm2_bias=torch.zeros(8, 1024, device="cuda")),
        "gemm1_alpha":
        dict(gemm1_alpha=torch.ones(8, device="cuda")),
        "gemm1_beta":
        dict(gemm1_beta=torch.ones(8, device="cuda")),
        "gemm1_clamp_limit":
        dict(gemm1_clamp_limit=torch.ones(8, device="cuda")),
        "output":
        dict(output=torch.empty(T, 1024, dtype=torch.bfloat16, device="cuda")),
        "do_finalize default":
        dict(do_finalize=True),
        "geglu":
        dict(activation_type=4),
        "llama4 routing method":
        dict(routing_method_type=3),
        "unknown routing method":
        dict(routing_method_type=10),
        "no per-token scale":
        dict(per_token_scale=None),
        "per-token scale dtype":
        dict(per_token_scale=kw["per_token_scale"].half()),
        "weights scale dtype":
        dict(gemm1_weights_scale=kw["gemm1_weights_scale"].view(torch.uint8)),
        "alpha shape":
        dict(output2_scale_scalar=kw["output2_scale_scalar"][:4]),
        "top_k":
        dict(top_k=4),
        "intermediate_size":
        dict(intermediate_size=256),
        "local_num_experts":
        dict(local_num_experts=4),
        "offset past the experts":
        dict(local_expert_offset=30),
        "strided routing":
        dict(topk_ids=kw["topk_ids"].t().contiguous().t()),
        "too many slots":
        dict(topk_ids=kw["topk_ids"][:1].expand(big, -1).contiguous(),
             hidden_states=kw["hidden_states"][:1].expand(big, -1).contiguous(),
             hidden_states_scale=kw["hidden_states_scale"][:1].expand(big, -1).contiguous(),
             per_token_scale=kw["per_token_scale"][:1].expand(big).contiguous()),
        "enable_pdl":
        dict(enable_pdl=1),
        "space":
        dict(space="full"),
    }


def test_public_op_rejects_unsupported_options():
    E_total, E, start, topk, Kd, I = SMALL.values()
    kw, _ = make_routed_case(4, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(12))
    for case, change in _invalid_cases(kw).items():
        with pytest.raises(InvalidInput):
            moe_nvfp4(**dict(kw, **change))
            pytest.fail(f"accepted: {case}")
    # K must be a multiple of 512 (the K step).
    kw256, _ = make_routed_case(4, E_total, E, start, topk, 256, I, torch.Generator(device="cuda").manual_seed(12))
    with pytest.raises(InvalidInput):
        moe_nvfp4(**kw256)
    with pytest.raises(TypeError):
        moe_nvfp4(**kw, gemm1_lora_delta=None)


@pytest.mark.parametrize(
    "env", ["FLASHINFER_NVFP4_4OVER6", "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH"])
def test_public_op_rejects_flashinfer_recipe_env(env, monkeypatch):
    """With one of these set to 1, FlashInfer requantizes the GEMM2 input with another recipe than the op's."""
    E_total, E, start, topk, Kd, I = SMALL.values()
    kw, _ = make_routed_case(4, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(15))
    monkeypatch.setenv(env, "1")
    with pytest.raises(InvalidInput):
        moe_nvfp4(**kw)
    monkeypatch.setenv(env, "0")
    moe_nvfp4(**kw)


def test_public_op_rejects_grad_tracked_inputs():
    E_total, E, start, topk, Kd, I = SMALL.values()
    kw, _ = make_routed_case(4, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(13))
    with pytest.raises(tlx_ops.UnsupportedBackward):
        moe_nvfp4(**dict(kw, per_token_scale=kw["per_token_scale"].clone().requires_grad_()))


def test_registered_as_a_tlx_op():
    assert tlx_ops.moe_nvfp4 is moe_nvfp4
    assert "moe_nvfp4" in tlx_ops.__all__
    specs = [spec for spec in CATALOG if spec.op == "moe_nvfp4"]
    assert [spec.arch for spec in specs] == ["sm100"]
    assert specs[0].dtypes == frozenset({"uint8"}) and not specs[0].supports_backward
    fn, _ = impl_for("moe_nvfp4", device=torch.device("cuda"))
    assert fn is K.moe_nvfp4
    with pytest.raises(UnsupportedOp):
        impl_for("moe_nvfp4", arch="sm90")


def test_torch_compile_matches_eager():
    E_total, E, start, topk, Kd, I = SMALL.values()
    kw, _ = make_routed_case(4, E_total, E, start, topk, Kd, I, torch.Generator(device="cuda").manual_seed(14))
    want = moe_nvfp4(**kw)
    torch._dynamo.reset()
    got = torch.compile(lambda d: moe_nvfp4(**d))(kw)
    same_rows(got, want)
