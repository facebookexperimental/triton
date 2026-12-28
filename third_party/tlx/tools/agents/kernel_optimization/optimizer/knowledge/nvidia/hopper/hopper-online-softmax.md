# Hopper Online Softmax

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels that maintain an online softmax recurrence — any reduction-then-renormalize pattern streaming across blocks with a running max, denominator, and accumulator. Skip for plain `tl.sum`/mean/var without an accompanying `exp`. These are generation rules: author the kernel correctly the first time, not debug heuristics.

## Subtract The Running Max Before exp

```python
# WRONG — overflows to +Inf for any score > ~88 in fp32
p = tl.exp(scores)

# RIGHT — subtract running max; result is in [0, 1]
m_ij = tl.maximum(m_i, tl.max(scores, 1))
p = tl.exp(scores - m_ij[:, None])
```

The subtraction pins the largest entry at exactly 1.0 and all others in (0, 1]. Without it, inputs above ~88 (fp32) or ~11 (fp16) overflow to `+Inf` and corrupt the row's reduction.

## Rebase Denominator And Accumulator On Every Max Update

```python
# WRONG — l_i still references the OLD max; normalization is wrong
m_ij = tl.maximum(m_i, tl.max(scores, 1))
p = tl.exp(scores - m_ij[:, None])
l_i = l_i + tl.sum(p, 1)

# RIGHT — guard an all-masked row, then rescale by alpha first
m_ij = tl.maximum(m_i, tl.max(scores, 1))
m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
alpha = tl.exp(m_i - m_safe)
p = tl.exp(scores - m_safe[:, None])
l_i = l_i * alpha + tl.sum(p, 1)
acc = acc * alpha[:, None]             # accumulator must rebase too
m_i = m_ij
```

Initialize `m_i` to `-inf` and both `l_i` and `acc` to zero. Both `l_i` and `acc` carry an implicit `exp(-m_i)` scale; when `m_i` changes, rescale both by `alpha` to stay consistent. Forgetting `acc` is the most common bug: the kernel passes smoke tests on flat inputs (where `m_ij` rarely changes) and fails on peaked, real-world distributions — wrong output on long reduction axes but correct on short ones.

The `m_safe` guard covers the row causal and varlen masks produce most often. When no score in the row has been visible yet, `m_ij` is still `-inf`, and subtracting it directly turns `-inf - (-inf)` into NaN in both `alpha` and `p`. Substituting zero as the shift leaves `p` at zero and the row's state untouched, while `m_i` itself keeps the true `-inf` for the next block. Test the updated max, not the old one alone: an old `m_i == -inf` is also the ordinary first finite block.

## Broadcast The Per-Row Scalar Explicitly

```python
# WRONG — l_i is [BM], acc is [BM, HEAD_DIM]; implicit broadcast may transpose
acc = acc / l_i

# RIGHT — explicit singleton dim, with zero denominator left as zero
acc = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
```

Triton broadcast rules are explicit: a missing `[:, None]` silently aligns to the wrong (trailing) axis when sizes permit. Always add it. Guard the denominator on `l_i == 0`, since a row that never saw a valid score has a zero accumulator and should write zero rather than NaN. A guard on `m_i == 0` isn't equivalent: a row whose valid scores are all zero has max zero, and it still needs normalization to return the mean of V rather than the sum.

## Keep One Convention Across The Recurrence

- **Reciprocal vs denominator**: storing `1/l_i` changes the rebase math; mixing conventions with a `+1.0` epilogue init is a guaranteed silent wrong result — pick one and hold it.
- **exp vs exp2**: if the inner loop uses `tl.math.exp2` for SFU-direct lowering, scale the scores by `log2(e)` first and then use base 2 throughout the recurrence. Renaming the functions without the scale isn't a convention change; it's a different softmax.

```python
LOG2E: tl.constexpr = 1.4426950408889634
scores = scores * LOG2E  # exactly once per block — fold it into qk_scale when the kernel has one
m_ij = tl.maximum(m_i, tl.max(scores, 1))
m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
alpha = tl.math.exp2(m_i - m_safe)
p = tl.math.exp2(scores - m_safe[:, None])
```

Scale before the max, so `m_i` lives in base-2 units alongside the scores; `-inf` masks survive the positive scale unchanged. A literal `exp` to `exp2` swap instead computes `softmax(ln2 * scores)`, where a row scoring `[0, 1]` weights its keys `1:2` rather than `1:e`. One short block is enough to show that, and only a row whose valid scores are all equal, or that has one valid key, hides it. Mixing bases isn't a constant-factor drift either: when `p` and `alpha` disagree about the base, every nonzero change in the running max rescales the prior `l_i` and `acc` by a wrong factor that depends on how far the max moved. Long axes and peaked inputs just give the max more chances to move.

The stored log-sum-exp inherits the base. `m_i + tl.math.log2(l_i)` is a base-2 LSE, which is what you want when the consumer scales its own scores by `log2(e)` the same way; multiply it by `0.6931471805599453` before handing it to anything that expects natural log. Don't fix an interface mismatch by changing the `log` alone.

## Avoid The Softmax Failure Modes

- `+Inf` after the first iteration: missing max-subtract — add `m_ij` and subtract before `exp`.
- NaN only on fully masked rows: the recurrence subtracted `-inf` from itself or divided by zero — use `m_safe` in the loop and the `l_i == 0` guard in the epilogue.
- An all-zero-score row returns a sum: the epilogue guarded `m_i == 0` instead of the denominator — normalize it; its max is legitimately zero.
- Wrong on long axes, right on short: `acc` not rebased — multiply by `alpha[:, None]` BEFORE accumulating.
- Shape-rank compile error on `acc / l_i`: missing broadcast dim — add `[:, None]`.
- Wrong even on one short block whose scores aren't all equal: `exp2` without the `log2(e)` score scale — and wrong only once a later block raises the max, when `p` and `alpha` use different bases. Scale the scores once, then keep `p`, `alpha`, and the LSE in that base.

## Validate The Recurrence

Verify correctness at the kernel's standard dtype tolerance on peaked, flat, and long-reduction-axis inputs, and include a fully masked row, an all-zero-score row, and a row that becomes valid only in a later block. For an `exp2` recurrence, check it against a natural-`exp` reference on a block with unequal scores and on a row whose later block raises the running max: the first catches a missing `log2(e)` scale, and the second catches a base mismatch between `p` and `alpha`. Boundary tiles and repeated launches still matter, while flat smoke tests alone cannot catch a missing rebase, a missing scale, or mixed bases. Promote only with passing correctness; this pattern is correctness-load-bearing, not a perf lever.
