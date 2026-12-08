"""CPU tests of the Muse Spark Open serving API."""

from types import SimpleNamespace

import pytest
import torch

from third_party.tlx.tutorials.amd_muse_spark_decode import serving
from third_party.tlx.tutorials.amd_muse_spark_decode.fixtures import make_verify_batch
from third_party.tlx.tutorials.amd_muse_spark_decode.kernels.weights import bf16_tiles
from third_party.tlx.tutorials.amd_muse_spark_decode.reference import attention

HIDDEN, OWNED, POOLED, EXPERTS = 8192, 1024, 4096, 256


def test_admission():
    assert [serving.max_requests(q) for q in (1, 2, 8, 9)] == [16, 2, 2, 0]
    assert all(serving.supports(rows, 1) for rows in range(1, 17))
    assert not serving.supports(17, 1)
    assert serving.supports(8, 8) and serving.supports(16, 8)
    assert not serving.supports(24, 8) and not serving.supports(12, 8)


def test_row_lengths_and_slots():
    seq_lens = torch.tensor([5, 9, 3], dtype=torch.int32)
    decode = serving.row_lengths(seq_lens, 2, 1)
    assert decode.tolist() == [5, 9] and decode.data_ptr() == seq_lens.data_ptr()
    verify = serving.row_lengths(torch.tensor([20, 9]), 16, 8)
    assert verify.dtype == torch.int32
    assert verify.tolist() == list(range(13, 21)) + list(range(2, 10))
    loc = torch.tensor([7, 3, 0, 99], dtype=torch.int64)
    swa = torch.arange(100, dtype=torch.int64) * 10
    assert serving.map_slots(loc, 3).tolist() == [7, 3, 0]
    assert serving.map_slots(loc, 3, swa).tolist() == [70, 30, 0]
    assert serving.map_slots(torch.tensor([-1]), 1, swa).tolist() == [0]


def logical_layer(seed=0, rank=3):
    """Random checkpoint tensors in SGLang's shapes, and the expected pack (sgl-amd-mono's pack.py order)."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=g).to(dtype)

    t = dict(qkvg=rnd(2304, HIDDEN), o=rnd(HIDDEN, OWNED), attn_gate=(rnd(1, HIDDEN, dtype=torch.float32),
                                                                      rnd(HIDDEN, dtype=torch.float32)),
             pre_ffn_norm=rnd(HIDDEN), router=rnd(HIDDEN, EXPERTS, dtype=torch.float32),
             router_bias=rnd(EXPERTS, dtype=torch.float32), pre_expert_proj=rnd(POOLED, HIDDEN),
             pre_expert_norm=rnd(POOLED), post_expert_norm=rnd(POOLED), post_expert_proj=rnd(HIDDEN, POOLED),
             post_ffn_norm=rnd(HIDDEN), ffn_gate=(rnd(HIDDEN, dtype=torch.float32), rnd(HIDDEN, dtype=torch.float32)),
             next_attn_norm=rnd(HIDDEN, dtype=torch.float32), cos_sin=rnd(64, 64, dtype=torch.float32))
    own, pool_own = slice(rank * OWNED, (rank + 1) * OWNED), slice(rank * 512, (rank + 1) * 512)
    expected = dict(qkvg=bf16_tiles(t["qkvg"]), o=bf16_tiles(t["o"]), alpha1=t["attn_gate"][0].reshape(-1)[own],
                    beta1=t["attn_gate"][1][own], pre_gain=t["pre_ffn_norm"].float()[own], router=t["router"][own].T,
                    router_bias=t["router_bias"], pool=bf16_tiles(t["pre_expert_proj"][pool_own]),
                    pre_exp_gain=t["pre_expert_norm"].float(), pen_gain=t["post_expert_norm"].float()[pool_own],
                    post=bf16_tiles(t["post_expert_proj"][own]), post_gain=t["post_ffn_norm"].float(),
                    alpha2=t["ffn_gate"][0][own], beta2=t["ffn_gate"][1], in_gain=t["next_attn_norm"],
                    cos_sin=t["cos_sin"])
    return t, expected


def assert_bits(actual, expected, name):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
    assert actual.is_contiguous(), name
    assert torch.equal(actual.view(torch.uint8), expected.contiguous().view(torch.uint8)), name


def test_pack_layer_shapes_and_order():
    rank = 3
    tensors, expected = logical_layer(rank=rank)
    packed = serving.pack_layer(rank=rank, **tensors)
    for name, want in expected.items():
        assert_bits(getattr(packed, name), want, name)
    assert packed.router.shape == (EXPERTS, OWNED) and packed.pool.shape == (512, HIDDEN)
    assert packed.experts is None
    with pytest.raises(ValueError):
        serving.pack_layer(rank=rank, **{**tensors, "router": tensors["router"].T.contiguous()})


def test_expert_exchange_matches_rank_slices():
    world, local, inter, k = 4, 2, 16, 6
    full = torch.randint(0, 256, (world * local, 2 * inter, k), dtype=torch.uint8)
    down = torch.randint(0, 256, (world * local, k, inter), dtype=torch.uint8)
    sent = [
        serving.expert_parts(full[r * local:(r + 1) * local], full[r * local:(r + 1) * local, :, :2],
                             down[r * local:(r + 1) * local], down[r * local:(r + 1) * local], world)
        for r in range(world)
    ]
    for dest in range(world):
        # all_to_all: rank dest receives every source's part dest, in source (global expert) order.
        w13 = torch.cat([sent[src][0][dest] for src in range(world)])
        w2 = torch.cat([sent[src][2][dest] for src in range(world)])
        rows = slice(dest * inter // world, (dest + 1) * inter // world)
        torch.testing.assert_close(w13, torch.cat((full[:, rows], full[:, inter:][:, rows]), dim=1), rtol=0, atol=0)
        torch.testing.assert_close(w2, down[:, :, rows], rtol=0, atol=0)
    assert serving.layer_bytes() == sum(s[0] * st[0] for s, st in serving.prepared_layout(8).values())


class FakeRunner(serving.Runner):
    """``serving.Runner`` with recorded launches and stand-in mailboxes."""

    def __init__(self, **kw):
        self.calls = []
        peer = SimpleNamespace(scratch=torch.zeros(8, dtype=torch.int64), addresses=torch.zeros(8, dtype=torch.int64))
        super().__init__(rank=2, device="cpu", peer=peer, **kw)


@pytest.fixture
def runner(monkeypatch):

    def record(*args, **kw):
        runner.calls.append(kw)

    monkeypatch.setattr(serving, "launch_rows", record)
    runner = FakeRunner()
    weights = serving.LayerWeights(*(None, ) * 16, experts=(None, ) * 4)
    for i in (1, 2, 3):
        runner.add_layer(i, weights, full=i == 2)
    return runner


def test_runner_page_tables(runner):
    a = torch.zeros(4, HIDDEN, dtype=torch.bfloat16)
    h = torch.zeros(4, HIDDEN)
    cache = torch.zeros(1, 2, 64, dtype=serving.FP8)
    lens = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    slots = torch.arange(4, dtype=torch.int32)
    common = dict(seq_lens=lens, k_cache=cache, v_cache=cache, write_slots=slots, whole_rows=True)
    # One request: row 0 at the constant stride.
    table = torch.arange(3 * 10, dtype=torch.int32).view(3, 10)
    runner.launch(3, h[:1], a[:1], page_table=table, rows=1, **common)
    call = runner.calls[-1]
    assert call["table_stride"] == serving.TABLE_STRIDE and call["page_table"].data_ptr() == table.data_ptr()
    # Several requests at a row stride of 16 k: read in place.
    wide = torch.arange(4 * 32, dtype=torch.int32).view(4, 32)
    runner.launch(3, h, a, page_table=wide, rows=4, **common)
    assert runner.calls[-1]["table_stride"] == 32 and runner.calls[-1]["page_table"].data_ptr() == wide.data_ptr()
    # Any other stride: copied once a step into the fixed-stride tables.
    odd = torch.arange(4 * 10, dtype=torch.int32).view(4, 10)
    with pytest.raises(RuntimeError, match="bind"):
        runner.launch(3, h, a, page_table=odd, rows=4, **common)
    runner.bind(max_pages=20)
    runner.launch(3, h, a, page_table=odd, rows=4, **common)
    got = runner.calls[-1]
    assert got["table_stride"] == 32 and torch.equal(got["page_table"][:, :10], odd)
    runner.launch(1, h, a, page_table=odd, rows=4, **common)
    assert runner.calls[-1]["page_table"].data_ptr() == got["page_table"].data_ptr()  # one copy a step
    runner.end_step()
    assert runner.step.item() == 1 and not runner._memo


def test_runner_residual_hand_off(runner):
    rows = 2
    stream = torch.randn(rows, HIDDEN)
    a = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    cache = torch.zeros(1, 2, 64, dtype=serving.FP8)
    common = dict(seq_lens=torch.tensor([3, 4]), k_cache=cache, v_cache=cache,
                  page_table=torch.zeros(2, 16, dtype=torch.int32), write_slots=torch.tensor([1, 2]), rows=rows)
    # Layer 1 has a registered successor: it keeps this rank's columns.
    h, a1 = runner.launch(1, stream, a, **common)
    call = runner.calls[-1]
    assert not call["whole_rows"] and h.shape == (rows, OWNED)
    torch.testing.assert_close(call["h"], stream[:, 2 * OWNED:3 * OWNED])
    assert call["seq_len"].dtype == torch.int32 and call["slots"].dtype == torch.int32
    h2, a2 = runner.launch(2, h, a1, **common)
    assert runner.calls[-1]["h"].data_ptr() == h.data_ptr() and h2.data_ptr() != h.data_ptr()
    # Layer 3 is the last: whole rows into the caller's stream.
    out, _ = runner.launch(3, h2, a2, out=stream, **common)
    assert runner.calls[-1]["whole_rows"] and out is stream
    with pytest.raises(ValueError):
        runner.launch(1, stream, a, **{**common, "rows": 17})


def test_runner_verify_rows(runner):
    rows, q = 16, 8
    cache = torch.zeros(1, 2, 64, dtype=serving.FP8)
    runner.launch(2, torch.zeros(rows, HIDDEN), torch.zeros(rows, HIDDEN,
                                                            dtype=torch.bfloat16), seq_lens=torch.tensor([40, 9]),
                  k_cache=cache, v_cache=cache, page_table=torch.zeros(2, 16, dtype=torch.int32),
                  write_slots=torch.arange(rows), rows=rows, q_len=q, whole_rows=True)
    call = runner.calls[-1]
    assert call["q_len"] == q and call["full"]
    assert call["seq_len"].tolist() == list(range(33, 41)) + list(range(2, 10))
    assert runner.variants(16, 8) == {(f, 16, 8, w) for f in (False, True) for w in (False, True)}
    assert runner.variants(24, 8) == set()


def test_verify_reference_is_causal():
    """A verify row attends to its request's earlier draft rows and to no later one."""
    batch = make_verify_batch(torch.device("cpu"), 0, (40, ), 8, 5)
    assert torch.equal(batch.page_table[0], batch.page_table[7])
    assert batch.lengths == tuple(range(33, 41)) and batch.slots.unique().numel() == 8
    g = torch.Generator().manual_seed(1)
    weights = {"qkvg": (torch.randn(2304, HIDDEN, generator=g) / 90).bfloat16()}

    def run(rows, k, v):
        return attention(weights, batch.a[rows], batch.lengths[rows], batch.slots[rows], batch.page_table[rows], k, v,
                         full=True, window=2047)

    together = run(slice(0, 8), batch.k_cache.clone(), batch.v_cache.clone())
    k, v = batch.k_cache.clone(), batch.v_cache.clone()
    run(slice(0, 7), k, v)  # the earlier rows write their keys first
    torch.testing.assert_close(together[7], run(slice(7, 8), k, v)[0])
    # Without the earlier draft rows' keys the last row's attention differs.
    alone = run(slice(7, 8), batch.k_cache.clone(), batch.v_cache.clone())[0]
    assert (together[7].float() - alone.float()).abs().amax() > 1e-2
