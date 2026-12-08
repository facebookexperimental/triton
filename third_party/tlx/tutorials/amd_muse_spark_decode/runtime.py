"""Private plain-decode test helper for the original layer launch."""

from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950 import _runner as serving
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.muse_spark import layer

WIDTHS = serving.WIDTHS
PAGE_SIZE = serving.PAGE_SIZE
WINDOW = serving.WINDOW  # The published Muse Spark Open runner includes the current token.


def scratch_pairs(rows, full):
    if rows not in WIDTHS:
        raise ValueError(f"Expected plain-decode width in {WIDTHS}, got {rows}")
    multi = layer.served_multi_req(full, rows, 1)
    return layer.layer_plan(full, rows, 1, True, False, False, multi).scratch_pairs


def launch_decode(peer, step, parity_slot, weights, batch, h_out, a_out, *, rank, full, compile_only=False):
    """Launch one token per request. All ranks use the same step, width and layer kind.

    Step is a device int32 scalar and must advance on each invocation. The
    caller synchronizes all ranks before reusing the mailbox for another step.
    """
    rows = batch.h.shape[0]
    pairs = scratch_pairs(rows, full)
    if peer.scratch.numel() < pairs:
        raise ValueError(f"Need {pairs} int64 scratch entries for d{rows}")
    return serving.launch_rows(
        peer.scratch,
        step,
        parity_slot,
        peer.addresses,
        weights,
        rank=rank,
        full=full,
        rows=rows,
        q_len=1,
        whole_rows=True,
        h=batch.h_owned,
        a=batch.a,
        h_out=h_out,
        a_out=a_out,
        seq_len=batch.seq_len,
        slots=batch.slots,
        page_table=batch.page_table,
        table_stride=batch.page_table.stride(0),
        k_cache=batch.k_cache,
        v_cache=batch.v_cache,
        kv_page=PAGE_SIZE,
        window=WINDOW,
        compile_only=compile_only,
    )
