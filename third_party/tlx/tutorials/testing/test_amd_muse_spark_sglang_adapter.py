"""CPU tests of the reference SGLang adapter's mapping, on fake SGLang objects."""

from types import SimpleNamespace

import pytest
import torch

from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950 import _runner as serving
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.weights import bf16_tiles
from third_party.tlx.tutorials.amd_muse_spark_decode import sglang_adapter as adapter
from third_party.tlx.tutorials.testing.test_amd_muse_spark_serving import (HIDDEN, OWNED, assert_bits, logical_layer)


class AiterAttnBackend(SimpleNamespace):
    pass


class SWAKVPool(SimpleNamespace):
    pass


class MuseSpark1xMxfp4Experts(SimpleNamespace):
    pass


class MuseSpark1xNativeExperts(SimpleNamespace):
    pass


class Mode:

    def __init__(self, name):
        self.name = name

    def is_decode(self):
        return self.name == "decode"


def fake_layer(i, n, tensors, window):
    norm = SimpleNamespace
    gate = SimpleNamespace(_alpha=tensors["attn_gate"][0], _beta=tensors["attn_gate"][1])
    ffn_gate = SimpleNamespace(_alpha=None, _beta=None, gate=torch.zeros(HIDDEN), temperature=0.3,
                               _coefficients=lambda x: (0.5, x.reshape(-1) + 2.0))
    experts = (MuseSpark1xNativeExperts if i in (0, n - 1) else MuseSpark1xMxfp4Experts)(native_dropped=False)
    rotary = None if window is None else SimpleNamespace(cos_sin_cache=tensors["cos_sin"])
    return SimpleNamespace(
        is_moe_layer=True, post_attention_residual_gate=gate, post_feedforward_residual_gate=ffn_gate,
        pre_feedforward_layernorm=norm(_effective_weight_cache=tensors["pre_ffn_norm"]),
        post_feedforward_layernorm=norm(_effective_weight_cache=None,
                                        _get_effective_weight=lambda: tensors["post_ffn_norm"].float()),
        self_attn=SimpleNamespace(qkv_proj=SimpleNamespace(weight=tensors["qkvg"]),
                                  o_proj=SimpleNamespace(weight=tensors["o"]), rotary_emb=rotary,
                                  pre_attn_norm=norm(_effective_weight_cache=tensors["next_attn_norm"]),
                                  attn=SimpleNamespace(sliding_window_size=window or -1, layer_id=i)),
        mlp=SimpleNamespace(experts=experts, router=SimpleNamespace(weight=tensors["router"]),
                            expert_bias=tensors["router_bias"],
                            pre_expert_proj=SimpleNamespace(weight=tensors["pre_expert_proj"]),
                            post_expert_proj=SimpleNamespace(weight=tensors["post_expert_proj"]),
                            pre_expert_norm=norm(_effective_weight_cache=tensors["pre_expert_norm"]),
                            post_expert_norm=norm(_effective_weight_cache=tensors["post_expert_norm"])))


def test_adapter_layers_and_pack():
    rank = 5
    tensors, expected = logical_layer(rank=rank)
    windows = (2047, 2047, None, 2047, None)
    layers = [fake_layer(i, 5, tensors, w) for i, w in enumerate(windows)]
    assert adapter.kernel_layers(layers) == [1, 2, 3]
    layers[2].mlp.experts.native_dropped = True
    assert adapter.kernel_layers(layers) == [1, 3]
    assert [adapter.is_full(layer) for layer in layers] == [False, False, True, False, True]
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        setattr(layers[1].mlp.experts, name, torch.empty(0))
        setattr(layers[2].mlp.experts, name, torch.empty(0))
    packed = adapter.layer_tensors(layers, 1, rank, tensors["cos_sin"])
    for name in ("qkvg", "o", "pool", "post"):
        packed[name] = bf16_tiles(packed[name])
    beta2 = torch.full((HIDDEN, ), 2.0)
    want = {
        **expected, "alpha2": torch.full((OWNED, ), 0.5), "beta2": beta2, "post_gain":
        tensors["post_ffn_norm"].bfloat16().float()
    }
    for name, value in want.items():
        assert_bits(packed[name], value, name)
    # A NoPE layer takes the model's rotary table.
    other = torch.zeros(3, 64)
    assert adapter.layer_tensors(layers, 2, rank, other)["cos_sin"] is other


def fake_backend(**kw):
    k = torch.zeros(64, 2, 64, dtype=serving.FP8)
    pool = SWAKVPool(full_to_swa_index_mapping=torch.arange(64) + 100,
                     layers_mapping={0: (0, True), 1: (0, False), 2:
                                     (1, True)}, get_kv_buffer=lambda layer_id: (k, k.clone()))
    meta = SimpleNamespace(kv_indices=torch.zeros(16, 32, dtype=torch.int32),
                           swa_page_table=torch.ones(16, 32, dtype=torch.int32))
    args = dict(kv_cache_dtype=serving.FP8, page_size=16, decode_uses_page_table=True, use_sliding_window_kv_pool=True,
                k_scale=torch.ones(1), v_scale=None, token_to_kv_pool=pool, forward_metadata=meta, max_num_pages=32)
    return AiterAttnBackend(**{**args, **kw}), pool


def test_adapter_cache_reasons():
    layers = [
        SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=i, sliding_window_size=w)))
        for i, w in enumerate((2047, -1, 2047))
    ]
    backend, pool = fake_backend()
    assert adapter.cache_reasons(backend, pool, layers, [0, 1, 2], 2047) == []
    for change in (dict(kv_cache_dtype=torch.bfloat16), dict(page_size=64), dict(decode_uses_page_table=False),
                   dict(k_scale=torch.full((1, ), 0.5)), dict(use_sliding_window_kv_pool=False)):
        bad, pool = fake_backend(**change)
        assert adapter.cache_reasons(bad, pool, layers, [0, 1, 2], 2047), change
    layers[1].self_attn.attn.sliding_window_size = 1023
    assert adapter.cache_reasons(backend, pool, layers, [1], 2047) == []
    assert adapter.cache_reasons(backend, pool, layers, [0], 1023)
    parallel = SimpleNamespace(tp_size=8, attn_tp_size=8, moe_ep_size=8)
    assert adapter.config_reasons(parallel, "fp8_e4m3", 16) == []
    assert adapter.config_reasons(parallel, "auto", 16)
    assert adapter.config_reasons(SimpleNamespace(tp_size=8, attn_tp_size=8, moe_ep_size=1), "fp8_e4m3", 16)


def bound_adapter():
    mono = object.__new__(adapter.TlxMonokernel)
    backend, pool = fake_backend()
    mono.layers = frozenset({1, 2})
    mono.shapes = adapter.WIDTHS
    mono.bound, mono.disabled, mono._ops, mono._owned = True, None, None, None
    mono.backend, mono.swa_map = backend, pool.full_to_swa_index_mapping
    k = torch.zeros(64, 2, 64, dtype=serving.FP8)
    mono.caches = {1: (k, k, False), 2: (k, k, True)}
    mono.workspace = SimpleNamespace(calls=[])
    mono.cos_sin = torch.empty(1, 64)
    mono.weights = {1: object(), 2: object()}

    def launch(attn_input, residual, weights, workspace, i, **kw):
        workspace.calls.append((i, residual, kw))
        whole = not kw["keep_residual_cols"]
        return attn_input, (kw["new_stream"] if whole else torch.zeros(attn_input.shape[0], OWNED))

    mono.api = SimpleNamespace(muse_decode_monokernel=launch)
    return mono


def test_adapter_step_shape(monkeypatch):
    mono = bound_adapter()
    monkeypatch.setattr(adapter, "current_backend", lambda: mono.backend)
    batch = SimpleNamespace(forward_mode=Mode("decode"))
    assert [mono.step_shape(batch, r) for r in (1, 3, 4, 16, 17)] == [1, None, 4, 16, None]
    assert mono.step_shape(SimpleNamespace(forward_mode=Mode("extend")), 4) is None
    verify = SimpleNamespace(forward_mode=Mode("verify"))
    assert [mono.step_shape(verify, r) for r in (8, 16, 24)] == [None, None, None]
    mono.disabled = ["reason"]
    assert mono.step_shape(batch, 4) is None


def test_missing_page_table_participates_in_first_bind_check(monkeypatch):
    mono = bound_adapter()
    mono.bound = False
    mono.backend.forward_metadata.swa_page_table = None
    decisions = []
    mono._agree = lambda ok: decisions.append(ok) or ok
    monkeypatch.setattr(adapter, "current_backend", lambda: mono.backend)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    assert mono.step_shape(SimpleNamespace(forward_mode=Mode("decode")), 1) is None
    assert mono.bound and mono.disabled and decisions == [False]


def test_adapter_launch_maps_the_batch(monkeypatch):
    mono = bound_adapter()
    monkeypatch.setattr(adapter, "current_backend", lambda: mono.backend)
    rows = 16
    batch = SimpleNamespace(forward_mode=Mode("decode"), seq_lens=torch.arange(2, rows + 2),
                            out_cache_loc=torch.arange(rows) + 3)
    stream = torch.zeros(rows, HIDDEN)
    a = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    out, _ = mono.launch(1, stream, a, batch, rows)
    i, residual, kw = mono.workspace.calls[-1]
    assert residual is stream and out is stream and mono._owned is not None
    assert kw["seq_lens"].tolist() == list(range(2, 18))
    assert kw["cache_loc"].tolist() == list(range(3, 19))
    assert kw["page_table"] is mono.backend.forward_metadata.kv_indices
    mono.launch(2, stream, a, batch, rows)
    i, residual, kw = mono.workspace.calls[-1]
    assert residual is not stream  # the columns the previous launch kept
    assert kw["cache_loc"].tolist() == list(range(103, 119))  # through the full-to-SWA table
    assert kw["page_table"] is mono.backend.forward_metadata.swa_page_table
    assert mono._owned is None
    mono.end_step()
    assert mono._ops is None
    decode = SimpleNamespace(forward_mode=Mode("decode"), seq_lens=torch.tensor([5, 6]), out_cache_loc=torch.arange(2))
    mono.launch(1, torch.zeros(2, HIDDEN), torch.zeros(2, HIDDEN, dtype=torch.bfloat16), decode, 2, whole_rows=True)
    assert mono.workspace.calls[-1][2]["seq_lens"].tolist() == [
        5, 6
    ] and not mono.workspace.calls[-1][2]["keep_residual_cols"]


def test_adapter_uses_current_graph_backend(monkeypatch):
    mono = bound_adapter()
    graph_backend, _ = fake_backend(token_to_kv_pool=mono.backend.token_to_kv_pool)
    monkeypatch.setattr(adapter, "current_backend", lambda: graph_backend)
    batch = SimpleNamespace(forward_mode=Mode("decode"), seq_lens=torch.tensor([5, 6]), out_cache_loc=torch.arange(2))
    shape = mono.step_shape(batch, 2)
    assert shape == 2
    stream = torch.zeros(2, HIDDEN)
    a = torch.zeros(2, HIDDEN, dtype=torch.bfloat16)
    mono.launch(1, stream, a, batch, shape)
    mono.launch(2, stream, a, batch, shape)
    assert mono.workspace.calls[0][2]["page_table"] is graph_backend.forward_metadata.kv_indices
    assert mono.workspace.calls[1][2]["page_table"] is graph_backend.forward_metadata.swa_page_table
    mono.end_step()
    graph_backend.token_to_kv_pool = object()
    assert mono.step_shape(batch, 2) is None
    graph_backend.token_to_kv_pool = mono.backend.token_to_kv_pool
    graph_backend.forward_metadata.swa_page_table = None
    assert mono.step_shape(batch, 2) is None


def test_adapter_is_not_imported_by_the_tutorial():
    import pathlib

    root = pathlib.Path(serving.__file__).parent
    for path in root.rglob("*.py"):
        if path.name != "sglang_adapter.py":
            assert "sglang_adapter" not in path.read_text(), path
    assert "import sglang" not in pathlib.Path(adapter.__file__).read_text().split("def build")[0]


def test_adapter_attaches_to_the_decoder(monkeypatch):
    """``self.model`` is SGLang's ``MuseSparkModel``: attribute reads fall through to the decoder, writes do not."""

    class MuseSparkModel(torch.nn.Module):

        def __init__(self, decoder):
            super().__init__()
            self.language_model = decoder

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.language_model, name)

    decoder = torch.nn.Module()
    built = []
    monkeypatch.setattr(adapter, "build", lambda model: built.append(model) or "mono")
    adapter.attach(SimpleNamespace(model=MuseSparkModel(decoder)))
    assert built == [decoder] and decoder.tlx_monokernel == "mono"


class StubApi(SimpleNamespace):
    """The serving API with recorded calls, for the adapter's build and bind."""

    def __init__(self):
        calls = []

        def pack(weights, *, full, group):
            calls.append(("weights", full))
            return weights["cos_sin"]

        class Workspace:

            def __init__(self, device, **kw):
                calls.append(("workspace", kw["cpu_group"]))

            def prepare(self, layers, *, caches, max_pages, shapes):
                calls.append(("prepare", sorted(layers), sorted(caches), max_pages, set(shapes)))

        super().__init__(calls=calls, muse_decode_monokernel_workspace=Workspace, muse_decode_monokernel_weights=pack)


def stub_model(windows):
    small = {
        name: torch.zeros(2)
        for name in ("qkvg", "o", "pre_ffn_norm", "router", "router_bias", "pre_expert_proj", "pre_expert_norm",
                     "post_expert_norm", "post_expert_proj", "post_ffn_norm", "next_attn_norm", "cos_sin")
    }
    small["router"] = torch.zeros(2, 2)
    small["attn_gate"] = (torch.zeros(2), torch.zeros(2))
    layers = [fake_layer(i, len(windows), small, w) for i, w in enumerate(windows)]
    for layer in layers:
        layer.self_attn.attn.sliding_window_size = 2047 if layer.self_attn.rotary_emb else -1
        experts = layer.mlp.experts
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            setattr(experts, name, torch.ones(4, 3, dtype=torch.uint8))
        layer.mlp.local_expert_start = 0
    k = torch.zeros(64, 2, 64, dtype=serving.FP8)
    pool = SWAKVPool(full_to_swa_index_mapping=torch.arange(64),
                     layers_mapping={i: (i, w is not None)
                                     for i, w in enumerate(windows)}, get_kv_buffer=lambda layer_id: (k, k.clone()))
    return SimpleNamespace(layers=layers), pool


@pytest.mark.parametrize(("keep", "preshuffled"), ((False, True), (True, True), (False, False)))
def test_adapter_keeps_stored_experts_until_bind(monkeypatch, keep, preshuffled):
    monkeypatch.setenv("SGLANG_TLX_MOE_A16W4", "1" if keep else "0")
    parallel = SimpleNamespace(tp_rank=0, tp_size=8, tp_group=SimpleNamespace(cpu_group=None, device_group=None))
    windows = (2047, 2047, None, 2047, None)
    for good in (False, True):
        api = StubApi()
        monkeypatch.setattr(adapter, "serving", lambda api=api: api)
        model, pool = stub_model(windows)
        mono = adapter.TlxMonokernel(model, parallel)
        assert sorted(mono.layers) == [1, 2, 3]
        assert api.calls == [("workspace", None)]
        stored = [layer.mlp.experts for layer in model.layers]
        for experts in stored:
            experts.a4w4_weights = object() if preshuffled else None
        assert all(e.w13_weight.numel() and not e.native_dropped for e in stored)
        backend, _ = fake_backend(token_to_kv_pool=pool, **({} if good else {"kv_cache_dtype": torch.bfloat16}))
        mono.bind(backend)
        built = [c for c in api.calls if c[0] == "weights"]
        if not good:
            # A failed check leaves SGLang's experts alone and the monokernel off.
            assert mono.disabled and not built and all(e.w13_weight.numel() for e in stored)
            assert mono.step_shape(SimpleNamespace(forward_mode=Mode("decode")), 4) is None
            continue
        assert mono.disabled is None and built == [("weights", False), ("weights", True), ("weights", False)]
        assert api.calls[-1] == ("prepare", [1, 2, 3], [1, 2, 3], 32, set(mono.shapes))
        for i, e in enumerate(stored):
            dropped = i in (1, 2, 3) and preshuffled and not keep
            assert e.native_dropped == dropped and (e.w13_weight.numel() == 0) == dropped
