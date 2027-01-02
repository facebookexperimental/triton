"""GPU-free TLX ops checks for invariance, wrapper validation and JIT globals.

API validation runs before dispatch, so those tests use bare tensor stand-ins.
Enforcement coverage lives in the per-architecture suites.
"""

import dataclasses
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from triton.tlx.ops import BitwiseInvarianceSpec, InvalidInput, Space, UnsupportedOp
from triton.tlx.ops import flash_attn as tlx_flash_attn
from triton.tlx.ops import grouped_gemm as tlx_grouped_gemm
from triton.tlx.ops import mm as tlx_mm
from triton.tlx.ops._catalog import any_enforces_invariance, invariant_vocab_for
from triton.tlx.ops._invariance import gemm_fixed_split_k, normalize_space

GEMM_VOCAB = frozenset({"M", "N", "K"})


def test_tlx_ops_jit_reads_only_portable_globals():
    from dis import get_instructions
    from importlib import import_module
    from pkgutil import walk_packages
    from types import CodeType, ModuleType

    import triton.language as tl
    from triton._utils import is_namedtuple
    from triton.compiler.code_generator import CodeGenerator
    from triton.runtime import Autotuner, Heuristics
    from triton.runtime.jit import JITCallable, JITFunction
    from triton.tlx.ops import kernels
    from triton.tlx.ops._catalog import CATALOG
    from triton.tlx.ops.kernels.hstu_cross_attn._util import _SpaceAutotuner

    def jit_functions(value):
        if isinstance(value, _SpaceAutotuner):
            value = value.full
        while isinstance(value, (Autotuner, Heuristics)):
            value = value.fn
        if isinstance(value, JITFunction):
            yield value
        elif isinstance(value, type) and getattr(value, "__triton_aggregate__", False):
            yield from (m for m in value.hash_attrs if isinstance(m, JITFunction))

    def global_reads(code):
        yield from (instr.argval for instr in get_instructions(code) if instr.opname == "LOAD_GLOBAL")
        for nested in code.co_consts:
            if isinstance(nested, CodeType):
                yield from global_reads(nested)

    def allowed(name, value):
        return (value is None or name in CodeGenerator.builtin_namespace
                or isinstance(value, (ModuleType, JITCallable, tl.constexpr, tl.dtype))
                or getattr(value, "__triton_builtin__", False) or getattr(value, "__triton_aggregate__", False)
                or getattr(value, "__module__", "").startswith(
                    ("triton.language", "triton.experimental.gluon.language")) or is_namedtuple(value))

    modules = set()
    bad = set()
    prefix = kernels.__name__ + "."
    for info in walk_packages(kernels.__path__, prefix):
        if info.name.rsplit(".", 1)[-1].startswith("bench"):
            continue
        module = import_module(info.name)
        modules.add(info.name)
        for fn in (fn for value in vars(module).values() for fn in jit_functions(value) if fn.__module__ == info.name):
            # used_global_vals also includes ordinary Python reads in constexpr functions.
            scope = fn.get_capture_scope()
            code = fn.fn.__code__
            for name in set(global_reads(code)).union(code.co_freevars):
                if name in scope and not allowed(name, scope[name]):
                    bad.add(f"{info.name}.{fn.__qualname__}: {name}")
    expected_modules = {spec.impl.partition(":")[0] for spec in CATALOG if spec.impl.startswith(prefix)}
    assert expected_modules <= modules, f"Missing TLX ops modules: {sorted(expected_modules - modules)}"
    assert not bad, "JIT reads require portable globals:\n" + "\n".join(sorted(bad))


def test_dims_canonicalizes_to_uppercase():
    assert BitwiseInvarianceSpec.dims("m", "K").invariant_dims == frozenset({"M", "K"})


def test_empty_spec_needs_nothing():
    spec = BitwiseInvarianceSpec()
    assert not spec.needs_bitwise()
    assert not spec.invariant_in_dim("M")
    assert spec.resolve(GEMM_VOCAB) is spec


def test_all_resolves_to_vocab():
    spec = BitwiseInvarianceSpec.all()
    assert spec.needs_bitwise()
    assert spec.resolve(GEMM_VOCAB).invariant_dims == GEMM_VOCAB


def test_all_rejects_explicit_dims():
    with pytest.raises(InvalidInput):
        BitwiseInvarianceSpec(invariant_dims=frozenset({"M"}), all_dims=True)


def test_unresolved_all_rejects_membership():
    with pytest.raises(InvalidInput):
        BitwiseInvarianceSpec.all().invariant_in_dim("M")


def test_resolve_rejects_unknown_dims():
    with pytest.raises(InvalidInput, match="ZZZ"):
        BitwiseInvarianceSpec.dims("M", "ZZZ").resolve(GEMM_VOCAB)


def test_spec_is_frozen_and_hashable():
    spec = BitwiseInvarianceSpec.dims("M")
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.all_dims = True
    assert len({spec, BitwiseInvarianceSpec.dims("M")}) == 1


def test_space_accepts_impl_specific_name():
    assert Space("heuristic_2cta").name == "heuristic_2cta"
    assert Space("bogus").name == "bogus"


def test_space_rejects_empty_name():
    with pytest.raises(InvalidInput):
        Space("")
    with pytest.raises(InvalidInput):
        Space(123)  # type: ignore[arg-type]


def test_space_rejects_non_spec_invariance():
    with pytest.raises(InvalidInput):
        Space("heuristic", invariance="M")


def test_space_defaults_to_no_invariance():
    assert Space("heuristic").invariance is None


def test_normalize_space():
    empty = BitwiseInvarianceSpec()
    assert normalize_space(None) == (None, empty)
    assert normalize_space(None, "heuristic") == ("heuristic", empty)
    assert normalize_space("full") == ("full", empty)
    spec = BitwiseInvarianceSpec.dims("M")
    assert normalize_space(Space("heuristic", invariance=spec)) == ("heuristic", spec)
    assert normalize_space(Space("full")) == ("full", empty)
    with pytest.raises(InvalidInput):
        normalize_space(42)


def test_all_with_empty_vocab_fails_closed():
    with pytest.raises(InvalidInput, match="vocabulary"):
        BitwiseInvarianceSpec.all().resolve(frozenset())
    assert not BitwiseInvarianceSpec().resolve(frozenset()).needs_bitwise()


def test_gemm_fixed_split_k():
    assert gemm_fixed_split_k(BitwiseInvarianceSpec()) is None
    assert gemm_fixed_split_k(BitwiseInvarianceSpec.dims("K")) == 1
    assert gemm_fixed_split_k(BitwiseInvarianceSpec.dims("M")) == 1
    assert gemm_fixed_split_k(BitwiseInvarianceSpec.all().resolve(GEMM_VOCAB)) == 1


def test_vocabularies():
    assert invariant_vocab_for("mm") == GEMM_VOCAB
    assert invariant_vocab_for("addmm") == GEMM_VOCAB
    assert invariant_vocab_for("mm_mxfp") == GEMM_VOCAB
    assert invariant_vocab_for("flash_attn") == frozenset({"B", "H", "SQ", "SKV", "D"})
    assert invariant_vocab_for("flash_attn_mxfp8") == frozenset({"B", "H", "SQ", "SKV", "D"})
    assert invariant_vocab_for("flash_attn_varlen") == frozenset({"TQ", "TKV", "H", "D"})
    assert invariant_vocab_for("prepare_flash_attn_varlen_backward") == frozenset({"TQ", "TKV", "H", "D"})
    assert invariant_vocab_for("flash_attn_varlen_backward") == frozenset({"TQ", "TKV", "H", "D"})
    assert invariant_vocab_for("grouped_gemm") == frozenset({"G", "M", "N", "K"})
    assert invariant_vocab_for("grouped_gemm_mxfp8") == frozenset({"G", "M", "N", "K"})
    assert invariant_vocab_for("hstu_attn_dev") == frozenset({"B", "LQ", "LKV", "H", "D"})
    assert invariant_vocab_for("hstu_cross_attn") == frozenset({"B", "LQ", "LKV", "H", "D"})
    assert invariant_vocab_for("kimi_delta_attention") == frozenset({"T", "H", "D"})
    assert invariant_vocab_for("kda_paged_prefill") == frozenset({"T", "H", "D"})
    assert invariant_vocab_for("kda_recurrent_decode") == frozenset({"T", "H", "D"})
    assert invariant_vocab_for("no_such_op") == frozenset()


def _mm_tensors():
    a = SimpleNamespace(ndim=2, shape=(8, 16), dtype="fp16", device="cuda:0")
    b = SimpleNamespace(ndim=2, shape=(16, 32), dtype="fp16", device="cuda:0")
    return a, b


def test_mm_rejects_unknown_dim_before_dispatch():
    a, b = _mm_tensors()
    with pytest.raises(InvalidInput, match="ZZZ"):
        tlx_mm(a, b, space=Space("heuristic", invariance=BitwiseInvarianceSpec.dims("M", "ZZZ")))


def test_mm_enforced_per_arch():
    import triton.tlx.ops as tlx_ops
    from triton.tlx.ops._catalog import CATALOG

    spec = BitwiseInvarianceSpec.dims("M")
    assert any_enforces_invariance("mm")
    enforced = {entry.arch for entry in CATALOG if entry.op == "mm" and entry.enforces_invariance}
    assert enforced == {"sm80", "sm90", "sm100", "sm107", "gfx942", "gfx950"}
    for entry in [entry for entry in CATALOG if entry.op == "mm"]:
        if entry.arch in enforced:
            tlx_ops._check_enforced("mm", entry, spec)
        else:
            with pytest.raises(UnsupportedOp, match="does not enforce"):
                tlx_ops._check_enforced("mm", entry, spec)


def test_flash_attn_refuses_unenforced_spec():
    q = SimpleNamespace(ndim=4)
    with pytest.raises(UnsupportedOp, match="does not enforce"):
        tlx_flash_attn(q, q, q, space=Space("full", invariance=BitwiseInvarianceSpec.dims("B")))


def test_grouped_gemm_refuses_unenforced_spec():
    import torch

    a = torch.empty(4, 8)
    b = torch.empty(16, 8).t()
    with pytest.raises(UnsupportedOp, match="does not enforce"):
        tlx_grouped_gemm([a], [b], space=Space("heuristic", invariance=BitwiseInvarianceSpec.dims("G")))


def test_grouped_gemm_rejects_invalid_space_name():
    import torch

    a = torch.empty(4, 8)
    b = torch.empty(16, 8).t()
    with pytest.raises(InvalidInput, match="does not provide"):
        tlx_grouped_gemm([a], [b], space="typo")
    with pytest.raises(InvalidInput, match="does not provide"):
        tlx_grouped_gemm([a], [b], space=Space("full"))


def _paged_decode_tensors(kv_layout="HND", packed=False, q_fp8=False, kv_fp8=False):
    import torch

    query = torch.empty((14, 16, 64), dtype=torch.float8_e4m3fn if q_fp8 else torch.bfloat16, device="cpu")
    x = 16 if kv_fp8 else 8
    shape = (4, 2, 64 // x, 64, x) if packed else ((4, 2, 64, 64) if kv_layout == "HND" else (4, 64, 2, 64))
    key = torch.empty(shape, dtype=torch.float8_e4m3fn if kv_fp8 else torch.bfloat16, device="cpu")
    return (query, key, torch.empty_like(key), torch.tensor([64, 65],
                                                            dtype=torch.int32), torch.zeros((2, 2), dtype=torch.int32))


@pytest.fixture
def paged_decode_dispatch(monkeypatch):
    import torch
    import triton.tlx.ops as ops
    from triton.tlx.ops._catalog import impl_for

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    def bind(arch, op="paged_attention_decode"):
        implementation, spec = impl_for(op, arch=arch)
        mock = create_autospec(implementation, return_value=object())
        monkeypatch.setattr(ops, "impl_for", lambda name, **kwargs: (mock, spec))
        return mock

    return bind


@pytest.mark.parametrize("arch,kv_layout,packed,q_fp8,kv_fp8", [
    ("gfx1250", "HND", False, False, False),
    ("gfx1250", "HND", True, False, False),
    ("gfx1250", "HND", True, False, True),
    ("gfx1250", "HND", True, True, True),
    ("gfx950", "HND", False, False, False),
    ("gfx950", "NHD", False, False, False),
    ("gfx950", "HND", True, False, False),
    ("gfx950", "NHD", False, False, True),
    ("gfx950", "HND", False, True, True),
])
def test_paged_decode_forwards_supported_options(paged_decode_dispatch, arch, kv_layout, packed, q_fp8, kv_fp8):
    import torch
    import triton.tlx.ops as ops

    tensors = _paged_decode_tensors(kv_layout, packed, q_fp8, kv_fp8)
    scales = {name: torch.ones(1, dtype=torch.float32) for name in ("k_descale", "v_descale")} if kv_fp8 else {}
    if q_fp8:
        scales["q_descale"] = torch.ones(1, dtype=torch.float32)
    mock = paged_decode_dispatch(arch)
    result = ops.paged_attention_decode(*tensors, query_length=7, sliding_window=2048, max_context_len=8192,
                                        kv_layout=kv_layout, **scales)
    assert result is mock.return_value
    mock.assert_called_once()
    args, kwargs = mock.call_args
    assert all(actual is expected for actual, expected in zip(args[:5], tensors))
    assert args[5:] == (0.125, 7, 2048, 8192, None, None, kv_layout)
    assert kwargs["causal"] is True
    assert kwargs["num_splits"] is None
    assert all(kwargs[name] is scales.get(name) for name in ("k_descale", "v_descale", "q_descale"))


@pytest.mark.parametrize("arch,kv_layout", [("gfx1250", "HND"), ("gfx950", "HND"), ("gfx950", "NHD")])
def test_paged_decode_workspace_forwards_layout(paged_decode_dispatch, arch, kv_layout):
    import triton.tlx.ops as ops

    query, key, value, _, table = _paged_decode_tensors(kv_layout)
    mock = paged_decode_dispatch(arch, "paged_attention_decode_workspace")
    result = ops.paged_attention_decode_workspace(query, key, value, table, query_length=7, sliding_window=2048,
                                                  max_context_len=8192, kv_layout=kv_layout)
    assert result is mock.return_value
    mock.assert_called_once()
    args, kwargs = mock.call_args
    assert all(actual is expected for actual, expected in zip(args[:4], (query, key, value, table)))
    assert args[4:] == (7, 2048, 8192, kv_layout, False)
    assert kwargs == {"num_splits": None}


@pytest.mark.parametrize("workspace", [False, True])
@pytest.mark.parametrize("kv_layout,q_fp8,kv_fp8", [("NHD", False, False), ("HND", False, True), ("HND", True, True)])
def test_paged_decode_gfx1250_rejects_unsupported_options(paged_decode_dispatch, workspace, kv_layout, q_fp8, kv_fp8):
    import torch
    import triton.tlx.ops as ops

    query, key, value, lengths, table = _paged_decode_tensors(kv_layout, q_fp8=q_fp8, kv_fp8=kv_fp8)
    op = "paged_attention_decode_workspace" if workspace else "paged_attention_decode"
    mock = paged_decode_dispatch("gfx1250", op)
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        if workspace:
            ops.paged_attention_decode_workspace(query, key, value, table, query_length=7, kv_layout=kv_layout)
        else:
            scales = {name: torch.ones(1) for name in ("k_descale", "v_descale")} if kv_fp8 else {}
            if q_fp8:
                scales["q_descale"] = torch.ones(1)
            ops.paged_attention_decode(query, key, value, lengths, table, query_length=7, kv_layout=kv_layout, **scales)
    mock.assert_not_called()


@pytest.mark.parametrize("name", ["k_descale", "v_descale", "q_descale"])
def test_paged_decode_gfx1250_rejects_bf16_descales(paged_decode_dispatch, name):
    import torch
    import triton.tlx.ops as ops

    mock = paged_decode_dispatch("gfx1250")
    with pytest.raises(InvalidInput, match="descale"):
        ops.paged_attention_decode(*_paged_decode_tensors(), query_length=7, **{name: torch.ones(1)})
    mock.assert_not_called()


@pytest.mark.parametrize("shape", [(), (2, 1)])
def test_paged_decode_rejects_nonvector_lengths(shape):
    import torch
    import triton.tlx.ops as ops

    query, key, value, _, table = _paged_decode_tensors()
    with pytest.raises(InvalidInput, match="1-D int32 or int64 context_lens"):
        ops.paged_attention_decode(query, key, value, torch.zeros(shape, dtype=torch.int32), table, query_length=7)


@pytest.mark.parametrize("q_fp8", [False, True])
@pytest.mark.parametrize("per_head", [False, True])
def test_paged_decode_gfx1250_preserves_fp8_backend(monkeypatch, q_fp8, per_head):
    import torch
    import triton.tlx.ops as ops
    from triton.tlx.ops._catalog import impl_for
    from triton.tlx.ops.kernels.paged_attn_fp8 import gfx1250_decode as fp8

    # These upstream FP8 geometries and metadata are outside the BF16 subset.
    query = torch.empty((6, 32, 128), dtype=torch.float8_e4m3fn if q_fp8 else torch.bfloat16)
    key = torch.empty((4, 8, 8, 32, 16), dtype=torch.float8_e4m3fn)
    value = torch.empty((4, 8, 2, 128, 16), dtype=key.dtype)
    lengths = torch.tensor([32, 33], dtype=torch.int64)
    table = torch.zeros((2, 4), dtype=torch.int64)[:, :2]
    scales = {name: torch.ones(8 if per_head else 1) for name in ("k_descale", "v_descale")}
    if q_fp8:
        scales["q_descale"] = torch.ones(32 if per_head else 1)
    implementation, spec = impl_for("paged_attention_decode", arch="gfx1250")
    monkeypatch.setattr(ops, "impl_for", lambda *args, **kwargs: (implementation, spec))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    mock = create_autospec(fp8.paged_attention_decode, return_value=object())
    monkeypatch.setattr(fp8, "paged_attention_decode", mock)
    out = torch.empty(query.shape, dtype=torch.bfloat16)
    workspace = (torch.empty(0), torch.empty(0))
    result = ops.paged_attention_decode(query, key, value, lengths, table, query_length=3, max_context_len=64,
                                        causal=False, num_splits=3, out=out, workspace=workspace, **scales)
    assert result is mock.return_value
    mock.assert_called_once()
    args, kwargs = mock.call_args
    assert all(actual is expected for actual, expected in zip(args[:5], (query, key, value, lengths, table)))
    assert args[5:9] == (128**-.5, 3, 0, 64)
    assert args[9] is out and args[10] is workspace and args[11] == "HND"
    assert kwargs["causal"] is False and kwargs["num_splits"] == 3
    assert all(kwargs[name] is scales.get(name) for name in ("k_descale", "v_descale", "q_descale"))


@pytest.mark.parametrize("q_fp8", [False, True])
def test_paged_decode_gfx1250_preserves_fp8_workspace(monkeypatch, q_fp8):
    import torch
    import triton.tlx.ops as ops
    from triton.tlx.ops._catalog import impl_for
    from triton.tlx.ops.kernels.paged_attn_fp8 import gfx1250_decode as fp8

    query, key, value, _, table = _paged_decode_tensors(packed=True, q_fp8=q_fp8, kv_fp8=True)
    implementation, spec = impl_for("paged_attention_decode_workspace", arch="gfx1250")
    monkeypatch.setattr(ops, "impl_for", lambda *args, **kwargs: (implementation, spec))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    mock = create_autospec(fp8.paged_attention_decode_workspace, return_value=object())
    monkeypatch.setattr(fp8, "paged_attention_decode_workspace", mock)
    result = ops.paged_attention_decode_workspace(query, key, value, table, query_length=7, max_context_len=128,
                                                  num_splits=3)
    assert result is mock.return_value
    mock.assert_called_once()
    args, kwargs = mock.call_args
    assert all(actual is expected for actual, expected in zip(args[:4], (query, key, value, table)))
    assert args[4:] == (7, 0, 128, "HND", False)
    assert kwargs == {"num_splits": 3}


@pytest.mark.parametrize("workspace", [False, True])
def test_paged_decode_gfx1250_fp8_requires_context_bound(monkeypatch, workspace):
    import torch
    import triton.tlx.ops as ops
    from triton.tlx.ops._catalog import impl_for

    query, key, value, lengths, table = _paged_decode_tensors(packed=True, kv_fp8=True)
    name = "paged_attention_decode_workspace" if workspace else "paged_attention_decode"
    implementation, spec = impl_for(name, arch="gfx1250")
    monkeypatch.setattr(ops, "impl_for", lambda *args, **kwargs: (implementation, spec))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    with pytest.raises(InvalidInput, match="max_context_len"):
        if workspace:
            ops.paged_attention_decode_workspace(query, key, value, table, query_length=7)
        else:
            ops.paged_attention_decode(query, key, value, lengths, table, query_length=7, k_descale=torch.ones(1),
                                       v_descale=torch.ones(1))


@pytest.mark.parametrize("option", ["causal", "num_splits", "out_gate"])
def test_paged_decode_gfx1250_rejects_bf16_fp8_only_options(paged_decode_dispatch, option):
    import torch
    import triton.tlx.ops as ops

    tensors = _paged_decode_tensors()
    options = {"causal": False, "num_splits": 3, "out_gate": torch.empty((14, 16 * 64), dtype=torch.bfloat16)}
    mock = paged_decode_dispatch("gfx1250")
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        ops.paged_attention_decode(*tensors, query_length=7, **{option: options[option]})
    mock.assert_not_called()


@pytest.mark.parametrize("options", [{"norm_gate": True}, {"num_splits": 3}])
def test_paged_decode_workspace_rejects_unsupported_bf16_options(paged_decode_dispatch, options):
    import triton.tlx.ops as ops

    query, key, value, _, table = _paged_decode_tensors()
    mock = paged_decode_dispatch("gfx1250", "paged_attention_decode_workspace")
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        ops.paged_attention_decode_workspace(query, key, value, table, query_length=7, **options)
    mock.assert_not_called()


@pytest.mark.parametrize("invalid", ["query_rank", "cache_rank", "zero_kv_heads", "nondividing_heads", "nontensor"])
def test_paged_decode_workspace_rejects_malformed_shapes(paged_decode_dispatch, invalid):
    import torch
    import triton.tlx.ops as ops

    query, key, value, _, table = _paged_decode_tensors()
    if invalid == "query_rank":
        query = torch.empty(1, dtype=query.dtype)
    elif invalid == "cache_rank":
        key = value = torch.empty(1, dtype=key.dtype)
    elif invalid == "zero_kv_heads":
        key = value = torch.empty((1, 0, 64, 64), dtype=key.dtype)
    elif invalid == "nondividing_heads":
        query = torch.empty((14, 15, 64), dtype=query.dtype)
    else:
        query = None
    mock = paged_decode_dispatch("gfx1250", "paged_attention_decode_workspace")
    with pytest.raises(InvalidInput):
        ops.paged_attention_decode_workspace(query, key, value, table, query_length=7)
    mock.assert_not_called()


@pytest.mark.parametrize("arch", ["gfx1250", "gfx950", "sm100"])
@pytest.mark.parametrize("workspace", [False, True])
@pytest.mark.parametrize("scalar", ["python", "numpy", "tensor"])
def test_paged_decode_accepts_integer_query_length(paged_decode_dispatch, arch, workspace, scalar):
    import numpy as np
    import torch
    import triton.tlx.ops as ops

    query_length = {"python": 7, "numpy": np.int64(7), "tensor": torch.tensor(7)}[scalar]
    fp8 = arch == "sm100"
    query, key, value, lengths, table = _paged_decode_tensors(packed=fp8, kv_fp8=fp8)
    op = "paged_attention_decode_workspace" if workspace else "paged_attention_decode"
    mock = paged_decode_dispatch(arch, op)
    if workspace:
        actual = ops.paged_attention_decode_workspace(query, key, value, table, query_length=query_length,
                                                      max_context_len=128)
    else:
        scales = dict(k_descale=torch.ones(1), v_descale=torch.ones(1)) if fp8 else {}
        actual = ops.paged_attention_decode(query, key, value, lengths, table, query_length=query_length,
                                            max_context_len=128, **scales)
    assert actual is mock.return_value
    mock.assert_called_once()
    forwarded = mock.call_args.args[4 if workspace else 6]
    assert type(forwarded) is int and forwarded == 7


@pytest.mark.parametrize("arch", ["gfx1250", "gfx950", "sm100"])
@pytest.mark.parametrize("workspace", [False, True])
@pytest.mark.parametrize("query_length", [True, 0, -1, 1.5, "7"])
def test_paged_decode_rejects_invalid_query_length(paged_decode_dispatch, arch, workspace, query_length):
    import torch
    import triton.tlx.ops as ops

    fp8 = arch == "sm100"
    query, key, value, lengths, table = _paged_decode_tensors(packed=fp8, kv_fp8=fp8)
    op = "paged_attention_decode_workspace" if workspace else "paged_attention_decode"
    mock = paged_decode_dispatch(arch, op)
    with pytest.raises(InvalidInput, match="positive int query_length"):
        if workspace:
            ops.paged_attention_decode_workspace(query, key, value, table, query_length=query_length)
        else:
            scales = dict(k_descale=torch.ones(1), v_descale=torch.ones(1)) if fp8 else {}
            ops.paged_attention_decode(query, key, value, lengths, table, query_length=query_length, **scales)
    mock.assert_not_called()


@pytest.mark.parametrize("arch", ["gfx1250", "gfx950", "sm100"])
@pytest.mark.parametrize("workspace", [False, True])
def test_paged_decode_rejects_device_query_length_without_reading(paged_decode_dispatch, arch, workspace):
    import torch
    import triton.tlx.ops as ops

    class DeviceScalar(torch.Tensor):

        @property
        def device(self):
            return torch.device("cuda")

        def __index__(self):
            raise AssertionError("device query_length was read on the host")

    # CPU storage with device metadata exercises validation without a GPU.
    query_length = torch.tensor(7).as_subclass(DeviceScalar)
    query, key, value, lengths, table = _paged_decode_tensors(packed=arch == "sm100", kv_fp8=arch == "sm100")
    op = "paged_attention_decode_workspace" if workspace else "paged_attention_decode"
    mock = paged_decode_dispatch(arch, op)
    with pytest.raises(InvalidInput, match="host integer or CPU integer tensor"):
        if workspace:
            ops.paged_attention_decode_workspace(query, key, value, table, query_length=query_length)
        else:
            ops.paged_attention_decode(query, key, value, lengths, table, query_length=query_length)
    mock.assert_not_called()


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
@pytest.mark.parametrize("kv_fp8", [False, True])
@pytest.mark.parametrize("shuffled", [False, True])
def test_paged_prefill_backend_cache_contract(monkeypatch, arch, kv_fp8, shuffled):
    from contextlib import nullcontext
    import torch
    import triton.tlx.ops as ops
    from triton.tlx.ops._catalog import spec_for
    from triton.tlx.ops import UnsupportedBackward

    q = torch.empty((8, 16, 64), dtype=torch.bfloat16)
    shape = (1, 2, 8, 64, 8) if shuffled else (1, 64, 2, 64)
    k = torch.empty(shape, dtype=torch.float8_e4m3fn if kv_fp8 else q.dtype)
    v = torch.empty_like(k)
    out = torch.empty_like(q)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    used = torch.tensor([64], dtype=torch.int64)
    table = torch.zeros((1, 1), dtype=torch.int32)
    k_scale = torch.tensor([0.5]) if kv_fp8 else None
    v_scale = torch.tensor([0.25]) if kv_fp8 else None
    calls = []

    def backend(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(ops, "impl_for", lambda *args, **kwargs: (backend, spec_for("paged_attention_prefill", arch)))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    def call():
        return ops.paged_attention_prefill(q, k, v, out, cu, 8, used, 64, 0.125, True, (-1, -1), table, 0, None,
                                           k_scale, v_scale, shuffled_kv_cache=shuffled)

    if (kv_fp8 and (shuffled or arch == "gfx1250")) or (shuffled and arch != "gfx1250"):
        with pytest.raises(InvalidInput):
            call()
        assert not calls
        return

    assert call() is out
    assert len(calls) == 1
    args, kwargs = calls[0]
    if arch == "gfx1250":
        assert args[4] is used
        assert kwargs["shuffled_kv_cache"] == shuffled
        assert "k_descale" not in kwargs and "v_descale" not in kwargs
    else:
        assert args[4].dtype == torch.int32
        assert torch.equal(args[4], used.to(torch.int32))
        assert kwargs["k_descale"] is k_scale and kwargs["v_descale"] is v_scale
        assert "shuffled_kv_cache" not in kwargs

    for tensor in (out, k_scale, v_scale):
        if tensor is not None:
            tensor.requires_grad_(True)
            with pytest.raises(UnsupportedBackward):
                call()
            tensor.requires_grad_(False)
    assert len(calls) == 1


def test_paged_prefill_rejects_shuffled_linear_cache_before_dispatch(monkeypatch):
    import torch
    import triton.tlx.ops as ops

    q = torch.empty((8, 16, 64), dtype=torch.bfloat16)
    k = torch.empty((1, 64, 2, 64), dtype=q.dtype)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    used = torch.tensor([64], dtype=torch.int32)
    table = torch.zeros((1, 1), dtype=torch.int32)

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("Invalid shuffled-cache ranks must be rejected before device dispatch")

    monkeypatch.setattr(ops, "impl_for", unexpected_dispatch)
    with pytest.raises(InvalidInput, match="does not support.*5-D shuffled"):
        ops.paged_attention_prefill(q, k, k, torch.empty_like(q), cu, 8, used, 64, 0.125, True, (-1, -1), table, 0,
                                    None, None, None, shuffled_kv_cache=True)
