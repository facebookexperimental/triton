"""sm80 L1 correctness for ``tlx.ops.mm``."""

import re

import pytest
import torch
from triton._internal_testing import is_cuda
from triton.tlx.ops import BitwiseInvarianceSpec, InvalidInput
from triton.tlx.ops.kernels.mm import sm80
from triton.tlx.ops.kernels.mm._shapes import SM90_FOCUS, SYNTHETIC

from mm_test_utils import REL_PRECISION, run_mm_case, run_mm_invariance_case

pytestmark = pytest.mark.skipif(not (is_cuda() and torch.cuda.get_device_capability() == (8, 0)),
                                reason="requires an sm80 GPU")

ARCH = "sm80"


@pytest.mark.parametrize(
    "M, N, K, a_strides, b_strides, dtype_name",
    # SM90_FOCUS holds the small-M inference shapes, which take the split-K path here.
    list(SYNTHETIC) + list(SM90_FOCUS),
)
def test_mm(M, N, K, a_strides, b_strides, dtype_name):
    run_mm_case(ARCH, M, N, K, a_strides, b_strides, dtype_name, allow_decline=False)


def _operand(rows, cols, row_major, dtype=torch.float16):
    if row_major:
        return torch.randn((rows, cols), device="cuda", dtype=dtype)
    return torch.randn((cols, rows), device="cuda", dtype=dtype).t()


def _assert_close(actual, expected):
    precision = REL_PRECISION[actual.dtype]
    torch.testing.assert_close(actual, expected, atol=precision * expected.abs().max().item(), rtol=precision)


@pytest.mark.parametrize("tile", sm80._TILES)
@pytest.mark.parametrize("split_k", [1, 3])
@pytest.mark.parametrize("a_row_major, b_row_major", [(True, True), (True, False), (False, True), (False, False)])
def test_config(tile, split_k, a_row_major, b_row_major):
    """Every tile, with and without a K split, on ragged M, N and K in every layout."""
    torch.manual_seed(0)
    M, N, K = 712, 1000, 1000
    a, b = _operand(M, K, a_row_major), _operand(K, N, b_row_major)
    out = torch.empty((M, N), device="cuda", dtype=torch.float16)
    sm80._launch(a, b, out, sm80._config(*tile, split_k=split_k))
    _assert_close(out, torch.matmul(a, b))


@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_properties(0).total_memory < 16 * 2**30,
                    reason="needs 10 GiB of partials")
def test_split_k_partials_past_int32():
    """At 16384^2, the partials of split 8 onwards start past 2**31 elements."""
    torch.manual_seed(0)
    M, N, K = 16384, 16384, 9 * 64
    a, b = _operand(M, K, True), _operand(K, N, True)
    out = torch.empty((M, N), device="cuda", dtype=torch.float16)
    sm80._launch(a, b, out, sm80._config(128, 128, 64, 3, 4, split_k=9))
    _assert_close(out, torch.matmul(a, b))


@pytest.mark.parametrize("tile", sm80._ROW_BLOCK_TILES)
@pytest.mark.parametrize("a_row_major, b_row_major", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_row_block_config(tile, a_row_major, b_row_major, dtype):
    """Every row-block tile on ragged M and N in every layout, with a K loop longer than one round of stages."""
    torch.manual_seed(0)
    M, N, K = 712, 1000, 1024
    a, b = _operand(M, K, a_row_major, dtype), _operand(K, N, b_row_major, dtype)
    out = torch.empty((M, N), device="cuda", dtype=dtype)
    assert sm80._row_blocks_ok(a, b, out)
    sm80._launch(a, b, out, sm80._row_block_config(*tile))
    _assert_close(out, torch.matmul(a, b))


@pytest.mark.parametrize("tile", sm80._ROW_BLOCK_TILES)
@pytest.mark.parametrize("k_tiles", [1, 3, 7])
def test_row_block_short_k(tile, k_tiles):
    """K loops shorter than the stages, and ones that leave a remainder after whole rounds of them."""
    K = k_tiles * tile[2]
    torch.manual_seed(0)
    a, b = _operand(160, K, True), _operand(K, 256, True)
    out = torch.empty((160, 256), device="cuda", dtype=torch.float16)
    sm80._launch(a, b, out, sm80._row_block_config(*tile))
    _assert_close(out, torch.matmul(a, b))


@pytest.mark.parametrize("tile", sm80._ROW_BLOCK_TILES)
@pytest.mark.parametrize("pipelined", [(128, 128, 64, 3, 4), (64, 128, 32, 4, 4)])
@pytest.mark.parametrize("K", [1024, 1040])
def test_row_block_matches_pipelined_bitwise(tile, pipelined, K):
    """The curated space can pick a row-block tile for one shape and a pipelined tile for another, so bitwise
    invariance needs both to sum K in the same 16-wide steps, also when the row-block kernel runs the partial K block
    first and the pipelined one runs it last (K = 1040)."""
    torch.manual_seed(0)
    M, N = 712, 1000
    a, b = _operand(M, K, True), _operand(K, N, False)
    expected = torch.empty((M, N), device="cuda", dtype=torch.float16)
    sm80._launch(a, b, expected, sm80._config(*pipelined))
    out = torch.empty_like(expected)
    sm80._launch(a, b, out, sm80._row_block_config(*tile))
    assert torch.equal(out, expected)


@pytest.mark.parametrize("tile", sm80._ROW_BLOCK_TILES)
def test_row_block_mma_warps(tile):
    """Accelerate-matmul places the warps the hand-laid fragments assume: 1x4 for 16-row blocks, and 2x2 (two on the
    batch, two on N) for 32-row blocks run as batched dots. Otherwise every block would go through a layout conversion.
    """
    a, b = _operand(256, 1024, True), _operand(1024, 256, True)
    out = torch.empty((256, 256), device="cuda", dtype=torch.float16)
    sm80._mm_row_blocks_kernel.device_caches.clear()
    sm80._launch(a, b, out, sm80._row_block_config(*tile))
    (kernel, ) = [k for cache in sm80._mm_row_blocks_kernel.device_caches.values() for k in cache[0].values()]
    warps = set(re.findall(r"#ttg.nvidia_mma<\{[^}]*warpsPerCTA = \[([\d, ]+)\]", kernel.asm["ttgir"]))
    assert warps == {"1, 4" if tile[1] == 16 else "2, 1, 2"}


@pytest.mark.parametrize("tile", sm80._ROW_BLOCK_TILES)
@pytest.mark.parametrize("a_row_major, b_row_major", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("extra", [0, 1])
def test_row_block_k_tail(tile, a_row_major, b_row_major, extra):
    """A partial K block, alone and ahead of whole blocks."""
    torch.manual_seed(0)
    K = 3 * tile[2] * extra + 8 * (1 + extra)
    a, b = _operand(200, K, a_row_major), _operand(K, 264, b_row_major)
    out = torch.empty((200, 264), device="cuda", dtype=torch.float16)
    assert sm80._row_blocks_ok(a, b, out)
    sm80._launch(a, b, out, sm80._row_block_config(*tile))
    _assert_close(out, torch.matmul(a, b))


def test_row_blocks_ok():
    a, b = _operand(256, 1024, True), _operand(1024, 256, False)
    out = torch.empty((256, 256), device="cuda", dtype=torch.float16)
    assert sm80._row_blocks_ok(a, b, out)
    storage = torch.randn((256 * 1024 + 8, ), device="cuda", dtype=torch.float16)
    # A misaligned base, a unit-stride extent that is not a multiple of 8, and no unit stride at all.
    assert not sm80._row_blocks_ok(storage[1:256 * 1024 + 1].view(256, 1024), b, out)
    assert not sm80._row_blocks_ok(a[:, :1020], _operand(1020, 256, False), out)
    assert not sm80._row_blocks_ok(a[:, ::2], _operand(512, 256, False), out)
    # A partial first K block must keep the 16-wide mma steps where the other kernels have them.
    assert len(sm80._row_block_configs(1024, True)) == len(sm80._ROW_BLOCK_TILES)
    assert len(sm80._row_block_configs(1040, True)) == len(sm80._ROW_BLOCK_TILES)
    assert sm80._row_block_configs(1000, True) == []


def test_curated_and_full_measure_the_row_block_tiles():
    keys = {sm80._key(c) for c in sm80._row_block_configs(2048, True)}
    assert keys <= {sm80._key(c) for c in sm80._curated(2048, 2048, 2048, 108, None, True)}
    assert keys <= {sm80._key(c) for c in sm80._candidates(2048, 2048, 2048, None, True)}
    assert not keys & {sm80._key(c) for c in sm80._curated(2048, 2048, 2048, 108, None, False)}


def test_tuning_skips_candidates_that_cannot_run():
    """A candidate that runs out of resources is skipped, as in Triton's autotuner; if every one does, the error
    reaches the caller and nothing is cached."""
    from triton.runtime.errors import OutOfResources

    a, b = _operand(300, 520, True), _operand(520, 400, True)
    out = torch.empty((300, 400), device="cuda", dtype=torch.float16)
    launch = sm80._launch
    keep = []

    def fail_but_one(a, b, out, config):
        if not keep:
            keep.append(sm80._key(config))
        if sm80._key(config) != keep[0]:
            raise OutOfResources(1 << 20, 1 << 17, "shared memory")
        launch(a, b, out, config)

    sm80._launch = fail_but_one
    try:
        sm80._TUNED.clear()
        assert sm80._key(sm80._tuned(a, b, out, "curated", None)) == keep[0]
        keep[0] = None
        sm80._TUNED.clear()
        with pytest.raises(OutOfResources):
            sm80._tuned(a, b, out, "curated", None)
        assert not sm80._TUNED
    finally:
        sm80._launch = launch
        sm80._TUNED.clear()


def test_unaligned_and_strided_operands():
    """Strides are explicit, so odd K, a misaligned base and a padded row stride are all accepted."""
    from triton.tlx.ops import mm as tlx_mm

    torch.manual_seed(0)
    storage = torch.randn((300 * 1001 + 1, ), device="cuda", dtype=torch.float16)
    a = storage[1:].view(300, 1001)
    b = torch.randn((1001, 520), device="cuda", dtype=torch.float16)[:, :517]
    assert a.data_ptr() % 16 != 0 and b.stride(0) == 520
    _assert_close(tlx_mm(a, b), torch.matmul(a, b))


@pytest.mark.parametrize("M, N, K", [(706, 128, 3536), (706, 512, 20992), (7, 1024, 4992)])
def test_heuristic_splits_sub_wave_shapes(M, N, K):
    config = sm80.heuristic_config(M, N, K, 108)
    assert config.kwargs["SPLIT_K"] > 1
    tiles = -(-M // config.kwargs["BLOCK_M"]) * -(-N // config.kwargs["BLOCK_N"])
    assert tiles < 108


@pytest.mark.parametrize("M, N, K", [(706, 2560, 2560), (706, 2560, 20992)])
def test_heuristic_streams_k_over_a_ragged_last_wave(M, N, K):
    assert sm80.heuristic_config(M, N, K, 108).kwargs["STREAM_K"]


@pytest.mark.parametrize("tile", list(sm80._TILE_PERF))
@pytest.mark.parametrize("M, N, K", [(2048, 2048, 2048), (712, 2600, 1000), (300, 4000, 136)])
def test_stream_k(tile, M, N, K):
    """Whole data-parallel waves plus a stream-K tail, and a launch below one wave, in a mixed layout."""
    torch.manual_seed(0)
    a, b = _operand(M, K, True), _operand(K, N, False)
    out = torch.empty((M, N), device="cuda", dtype=torch.float16)
    sm80._launch(a, b, out, sm80._config(*tile, stream_k=True))
    _assert_close(out, torch.matmul(a, b))
    again = torch.empty_like(out)
    sm80._launch(a, b, again, sm80._config(*tile, stream_k=True))
    assert torch.equal(out, again)


def test_heuristic_does_not_split_full_shapes():
    assert sm80.heuristic_config(4096, 4096, 4096, 108).kwargs["SPLIT_K"] == 1


@pytest.mark.parametrize("space", ["heuristic", "curated", "full"])
def test_spaces(space):
    from triton.tlx.ops import mm as tlx_mm

    a, b = _operand(706, 128, True), _operand(128, 3536, False)
    _assert_close(tlx_mm(a, b, space=space), torch.matmul(a, b))


def test_default_space_is_curated(monkeypatch):
    from triton.tlx.ops import mm as tlx_mm

    spaces = []
    monkeypatch.setattr(sm80, "_tuned",
                        lambda a, b, out, space, *rest: spaces.append(space) or sm80._config(*sm80._CANONICAL[1]))
    a, b = _operand(256, 128, True), _operand(128, 256, True)
    _assert_close(tlx_mm(a, b), torch.matmul(a, b))
    assert spaces == ["curated"]


def test_curated_measures_the_model_picks_and_the_canonical_tiles():
    configs = sm80._curated(2048, 2048, 2048, 108, None)
    ranked = sm80._ranked(2048, 2048, 2048, 108, None)
    keys = [sm80._key(c) for c in configs]
    assert len(keys) == len(set(keys))
    assert all(sm80._key(c) in keys for c in ranked[:sm80._CURATED])
    assert all(sm80._key(sm80._config(*tile)) in keys for tile in sm80._CANONICAL)


def test_out():
    from triton.tlx.ops import mm as tlx_mm

    a, b = _operand(256, 128, True, torch.bfloat16), _operand(128, 256, True, torch.bfloat16)
    out = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
    assert tlx_mm(a, b, out=out) is out
    _assert_close(out, torch.matmul(a, b))


def test_column_major_out():
    from triton.tlx.ops import mm as tlx_mm

    a, b = _operand(300, 200, True), _operand(200, 136, True)
    out = torch.empty((136, 300), device="cuda", dtype=torch.float16).t()
    assert tlx_mm(a, b, out=out) is out
    _assert_close(out, torch.matmul(a, b))


def test_empty_k_gives_zeros():
    from triton.tlx.ops import mm as tlx_mm

    a, b = _operand(64, 0, True), _operand(0, 32, True)
    assert torch.equal(tlx_mm(a, b), torch.zeros((64, 32), device="cuda", dtype=torch.float16))


def test_rejects_invalid_out():
    from triton.tlx.ops import mm as tlx_mm

    a, b = _operand(256, 128, True), _operand(128, 256, True)
    out = torch.empty((255, 256), device="cuda", dtype=torch.float16)
    with pytest.raises(InvalidInput, match="out must be"):
        tlx_mm(a, b, out=out)


def test_rejects_unknown_space():
    from triton.tlx.ops import mm as tlx_mm

    a, b = _operand(256, 128, True), _operand(128, 256, True)
    with pytest.raises(InvalidInput, match="does not provide search space"):
        tlx_mm(a, b, space="unknown")


_INVARIANCE_SPECS = [
    BitwiseInvarianceSpec.dims("M"),
    BitwiseInvarianceSpec.dims("K"),
    BitwiseInvarianceSpec.all(),
]
_INVARIANCE_SHAPES = [
    (1024, 1024, 1024, (1024, 1), (1024, 1), "bf16"),
    (512, 2048, 512, (512, 1), (2048, 1), "bf16"),
    # Without a spec the heuristic would split K, and stream K, respectively.
    (706, 128, 3536, (3536, 1), (1, 3536), "fp16"),
    (706, 2560, 2560, (2560, 1), (1, 2560), "fp16"),
]


@pytest.mark.parametrize("spec", _INVARIANCE_SPECS)
@pytest.mark.parametrize("M, N, K, a_strides, b_strides, dtype_name", _INVARIANCE_SHAPES)
def test_mm_invariance(spec, M, N, K, a_strides, b_strides, dtype_name):
    run_mm_invariance_case(ARCH, M, N, K, a_strides, b_strides, dtype_name, spec)


@pytest.mark.parametrize("M, N, K", [(706, 128, 3536), (706, 2560, 2560)])
def test_invariance_disables_split_and_stream_k(M, N, K):
    config = sm80.heuristic_config(M, N, K, 108, max_split=1)
    assert config.kwargs["SPLIT_K"] == 1 and not config.kwargs["STREAM_K"]
