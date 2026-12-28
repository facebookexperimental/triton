# Blackwell Force-Async Dot

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX kernels containing a `tlx.async_dot` call that the compiler would otherwise execute synchronously: a dot with no `mBarriers` and no `force_async` is synchronous — the compiler performs no loop or operand-slicing analysis to make it async.

## Recognize the Synchronous Default

Apply when the dot must overlap surrounding work but carries no release barrier of its own — the canonical case is a multi-piece MMA where only the last piece carries the `mBarriers` release and the earlier pieces (which often carry whole-buffer views, not slices) would otherwise execute synchronously. Without the flag, the compiler makes such a dot synchronous by allocating its own barrier, attaching it as the completion barrier, and waiting on it immediately after the dot, so no later piece can even issue first:

1. `tlx.async_dot` is called with no `mBarriers` (absent or empty). A nonempty list already makes the dot async.
2. Something issued later in the same task owns completion: normally the last piece's `mBarriers`, whose arrival covers earlier pieces because tcgen05 MMAs complete in issue order, or a `tcgen05_commit` that makes its barrier track all prior tcgen05 work. A barrier wait on its own doesn't count, because nothing has told that barrier about the MMA.

Search for `tlx.async_dot` call sites and check the `mBarriers` argument; operand slicing and loop nesting don't affect the decision, and a straight-line sequence of pieces qualifies just as well as a loop. Keep the two kinds of ownership separate when you check a candidate: the last piece's release tells the producer the SMEM slot is free, while the accumulator still needs its own hand-off, usually a `tcgen05_commit` on a dedicated barrier after the K-loop.

## Add force_async=True at Qualifying Call Sites

```python
# One K step whose N is split into N_PIECES pieces sharing an A slot.
# BEFORE: every earlier piece is synchronous, so the pieces can't overlap
# each other or the surrounding memory traffic.
tlx.barrier_wait(smem_full[buf], phase)
for p in tl.static_range(N_PIECES):
    if p == N_PIECES - 1:
        tlx.async_dot(a_operand, buffers_B[buf * N_PIECES + p], acc_pieces[p],
                      use_acc=k > 0, mBarriers=[smem_empty[buf]],
                      out_dtype=tl.float32)
    else:
        tlx.async_dot(a_operand, buffers_B[buf * N_PIECES + p], acc_pieces[p],
                      use_acc=k > 0, out_dtype=tl.float32)

# AFTER: only the earlier pieces change. The last piece still releases the
# slot, and its in-order completion covers them.
tlx.barrier_wait(smem_full[buf], phase)
for p in tl.static_range(N_PIECES):
    if p == N_PIECES - 1:
        tlx.async_dot(a_operand, buffers_B[buf * N_PIECES + p], acc_pieces[p],
                      use_acc=k > 0, mBarriers=[smem_empty[buf]],
                      out_dtype=tl.float32)
    else:
        tlx.async_dot(a_operand, buffers_B[buf * N_PIECES + p], acc_pieces[p],
                      use_acc=k > 0, out_dtype=tl.float32, force_async=True)

# After the K-loop, in both versions: the accumulator hand-off.
tlx.tcgen05_commit(tmem_full)  # dedicated barrier, not smem_empty
```

Add the flag per call site, only where both conditions above hold. `N_PIECES == 1` needs no special case, because the only piece is also the last one and already carries the release. Leaving the flag off a dot that carries `mBarriers` keeps the owner visible, but the combination isn't a conflict — the frontend ORs the two, so the flag is merely redundant there.

## Avoid the Misapplication Failure Modes

- `force_async=True` on the only dot, or on the last piece, with no later `mBarriers` dot and no `tcgen05_commit`: nothing owns completion, so the SMEM slot has no release signal and the accumulator hand-off has nothing to wait on. Give that dot its barrier instead of the flag.
- The SMEM release attached to an earlier piece so the last piece can take the flag: the producer may refill the slot while later pieces are still reading it. The release always belongs to the last piece.
- Flag added where the dot already carries `mBarriers`: redundant, not conflicting. Drop it for clarity, but don't treat existing code that sets both as a bug.
- Flag added to a dot with nothing to overlap: no overlap target, whether or not it sits in a loop. Outer-loop pipelining (see `blackwell-tmem-accumulator-loop.md`, Pipeline the Handshake to Overlap Load and MMA) is the real lever there.

Triton-DSL note: no same-topic Triton-track skill exists. Plain `@triton.jit` `tl.dot` has no `force_async` parameter; this guidance applies only to explicit TLX `tlx.async_dot` call sites.

## Validate the Change

Verify bit-identical (or workload-tolerance) output across shapes, K trip counts, and piece counts, including `N_PIECES == 1` and a single K tile. Repeated launches matter here, because a missing release or a release on the wrong piece tends to show up as a hang or sporadic corruption rather than a steady wrong answer. Confirm the pieces overlap surrounding traffic (tensor-pipe vs memory-pipe profiles) and promote only on a stable end-to-end win.
