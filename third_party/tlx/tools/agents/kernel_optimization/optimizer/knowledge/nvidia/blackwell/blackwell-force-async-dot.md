# Blackwell Force-Async Dot

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX kernels containing a `tlx.async_dot` call that the compiler would otherwise execute synchronously: a dot with no `mBarriers` and no `force_async` is synchronous — the compiler performs no loop or operand-slicing analysis to make it async.

## Recognize the Synchronous Default

Apply when the dot must overlap surrounding work but carries no release barrier of its own — the canonical case is a multi-piece MMA where only the last piece carries the `mBarriers` release and the earlier pieces (which often carry whole-buffer views, not slices) would otherwise execute synchronously:

1. `tlx.async_dot` is called WITHOUT `mBarriers` (absent or `None`) — explicit barriers already force the async schedule.
2. A later dot or barrier in the same group owns completion, so this dot's result does not need synchronous draining.

Search for `tlx.async_dot` call sites and check the `mBarriers` argument; operand slicing and loop nesting do not affect the decision.

## Add force_async=True at Qualifying Call Sites

```python
# BEFORE: synchronous dot inside the loop; compute and memory serialize.
for i in range(0, N):
    b_slice = b_tiles[i]
    tlx.async_dot(a_tiles[buf_idx], b_slice, acc, use_acc=i > 0)

# AFTER: overlap the dot with surrounding memory traffic.
for i in range(0, N):
    b_slice = b_tiles[i]
    tlx.async_dot(a_tiles[buf_idx], b_slice, acc, use_acc=i > 0,
                  force_async=True)
```

Add the flag per call site, only where the condition above holds. Do NOT add it when `mBarriers` is set (barriers own the synchronization).

## Avoid the Misapplication Failure Modes

- `force_async=True` alongside `mBarriers=[...]`: conflicting sync ownership — drop the flag; the barrier schedule governs.
- Flag added to a non-loop dot with nothing to overlap: no overlap target; outer-loop pipelining (see `blackwell-tmem-accumulator-loop.md`, Pipeline the Handshake to Overlap Load and MMA) is the real lever there.
- Flag added where the dot already carries `mBarriers`: conflicting sync ownership — drop the flag.

Triton-DSL note: no same-topic Triton-track skill exists. Plain `@triton.jit` `tl.dot` has no `force_async` parameter; this guidance applies only to explicit TLX `tlx.async_dot` call sites.

## Validate the Change

Verify bit-identical (or workload-tolerance) output across shapes and trip counts, including `N = 1`. Confirm the dot overlaps surrounding traffic (tensor-pipe vs memory-pipe profiles) and promote only on a stable end-to-end win.
