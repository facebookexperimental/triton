"""Semantic restructuring on the logical dataflow view.

A rule returns a new Program and whether it keeps every rounding point. Exact
rules may run unconditionally; a rounding-changing rule is a strategy choice
that must pass the caller's accuracy budget.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
from collections.abc import Callable

import torch

from .semantic import _EVAL_BINARY, _EVAL_UNARY, Contract, Exchange, Map, Program, Reduce, Value


class Numerics(enum.Enum):
    """What a rewrite preserves, relative to the Program's numerical contract.

    The contract: values are exactly the ops written, except that a contraction's fp32
    accumulation order is unspecified (no GEMM implementation fixes it).
    """

    # Identical arithmetic.
    EXACT = "exact"
    # Equal under the contract: changes only contraction accumulation order.
    ACCUMULATION_ORDER = "accumulation_order"
    # Reorders fp32 arithmetic outside accumulation (products, scales): results can differ in the last fp32 bits.
    FP32_REASSOCIATION = "fp32_reassociation"
    # Moves a 16-bit rounding point: results can differ by 16-bit rounding error.
    ROUNDING_POINT_MOVED = "rounding_point_moved"
    # A hardware approximation of a transcendental with a documented maximum relative error.
    APPROXIMATE_INTRINSIC = "approximate_intrinsic"

    @property
    def needs_accuracy_check(self) -> bool:
        return self not in (Numerics.EXACT, Numerics.ACCUMULATION_ORDER)


class Guarantee(enum.Enum):
    """How far a rewrite's accuracy holds beyond the inputs it was checked on."""

    # Legal under the Program's numerical contract for every input.
    CONTRACT = "contract"
    # A bound that does not depend on the input distribution (e.g. one extra 16-bit rounding per element).
    BOUNDED = "bounded"
    # Checked on the device for every value its 16-bit input can take.
    EXHAUSTIVE = "exhaustive"
    # Accepted only because it matched on the sampled inputs; other inputs of the same shape can fail.
    SAMPLED = "sampled"


@dataclasses.dataclass(frozen=True)
class Rewrite:
    rule: str
    program: Program
    numerics: Numerics
    note: str
    guarantee: Guarantee = Guarantee.CONTRACT


def _clone(prog: Program) -> Program:
    return copy.deepcopy(prog)


def _replace_op(prog: Program, old: str, new_ops: list) -> None:
    i = next(i for i, op in enumerate(prog.ops) if op.out == old)
    prog.ops[i:i + 1] = new_ops


def _as_upcast(prog: Program, name: str) -> str | None:
    """Return x when ``name = cast(x -> fp32)`` and x is bf16/fp16."""
    op = prog.producer(name)
    if isinstance(op, Map) and op.fn == "cast" and op.dtype == torch.float32:
        src = op.args[0]
        if prog.values[src].dtype in (torch.bfloat16, torch.float16):
            return src
    return None


def fold_upcast_operands(prog: Program) -> Program:
    """``contract(fp32(a), fp32(b))`` -> ``contract(a, b)`` with fp32 accumulation.

    ``Numerics.ACCUMULATION_ORDER``: a product of two bf16/fp16 values is exact in fp32
    (and in TF32, whose mantissa holds bf16's), overflow to inf happens in both forms, and
    both accumulate in fp32; only the accumulation order may differ.
    """
    prog = _clone(prog)
    for c in prog.contracts():
        if c.scales:
            continue
        lhs, rhs = _as_upcast(prog, c.lhs), _as_upcast(prog, c.rhs)
        if lhs is None or rhs is None or prog.values[lhs].dtype != prog.values[rhs].dtype:
            # Mixed 16-bit operands stay an fp32 contraction: no MMA takes bf16 x fp16.
            continue
        _replace_op(prog, c.out, [Contract(c.out, lhs, rhs, c.reduce_axes)])
    prog.prune()
    return prog


def _factors(prog: Program, name: str) -> list[str | float | int]:
    """Flatten a tree of fp32 ``mul`` ops into its leaf factors."""
    op = prog.producer(name)
    if isinstance(op, Map) and op.fn == "mul" and len(prog.users(name)) <= 1:
        out = []
        for a in op.args:
            out.extend(_factors(prog, a) if isinstance(a, str) else [a])
        return out
    return [name]


def _axes(prog: Program, f: str | float | int) -> frozenset[str]:
    return frozenset(prog.values[f].axes) if isinstance(f, str) else frozenset()


def _build_product(prog: Program, factors: list, stem: str, ops: list) -> str:
    acc = factors[0]
    for f in factors[1:]:
        out = prog.fresh(stem)
        axes = tuple(dict.fromkeys(prog.values[acc].axes + (prog.values[f].axes if isinstance(f, str) else ())))
        prog.values[out] = Value(out, axes, torch.float32)
        ops.append(Map(out, "mul", (acc, f)))
        acc = out
    return acc


def commute_row_scale(prog: Program) -> list[Rewrite]:
    """R1: ``contract(round(s * x), w) -> s * contract(round(x), w)``.

    Legality: ``s`` is constant along every reduction axis of the contraction, and the
    product tree feeding the lhs has no other users. Numerics: ``ROUNDING_POINT_MOVED``
    when a cast sits between the product and the contraction, else ``FP32_REASSOCIATION``.

    ``s`` is any lhs factor that is constant along the reduction axes, e.g.
    RMSNorm's per-row ``rstd``. Moving it past the contraction removes the
    contraction's dependence on a full-row statistic, so the contraction can
    stream its lhs tile by tile. It changes rounding when a cast sits between
    the product and the contraction.
    """
    found = []
    for c in prog.contracts():
        if c.scales:
            # The lhs data is block-scaled along k; its factors are not plain values.
            continue
        src, rounded = c.lhs, None
        op = prog.producer(src)
        if isinstance(op, Map) and op.fn == "cast":
            rounded, src = op, op.args[0]
        factors = _factors(prog, src)
        red = frozenset(c.reduce_axes)
        scales = [f for f in factors if isinstance(f, str) and not (_axes(prog, f) & red) and prog.values[f].axes]
        rest = [f for f in factors if f not in scales]
        if not scales or not rest or not isinstance(rest[0], str):
            continue
        new = _clone(prog)
        ops: list = []
        lhs = _build_product(new, rest, "rs_lhs", ops)
        if rounded is not None:
            cast_out = new.fresh("rs_cast")
            new.values[cast_out] = Value(cast_out, new.values[lhs].axes, rounded.dtype)
            ops.append(Map(cast_out, "cast", (lhs, ), rounded.dtype))
            lhs = cast_out
        acc = new.fresh("rs_acc")
        new.values[acc] = Value(acc, new.values[c.out].axes, torch.float32)
        ops.append(Contract(acc, lhs, c.rhs, c.reduce_axes))
        scale = _build_product(new, scales, "rs_scale", ops)
        out_dtype = new.values[c.out].dtype
        if out_dtype == torch.float32:
            ops.append(Map(c.out, "mul", (acc, scale)))
        else:
            mul_out = new.fresh("rs_out")
            new.values[mul_out] = Value(mul_out, new.values[c.out].axes, torch.float32)
            ops += [Map(mul_out, "mul", (acc, scale)), Map(c.out, "cast", (mul_out, ), out_dtype)]
        _replace_op(new, c.out, ops)
        _toposort(new)
        new.prune()
        note = f"moved {scales} past contraction {c.out}"
        numerics = Numerics.FP32_REASSOCIATION if rounded is None else Numerics.ROUNDING_POINT_MOVED
        # One 16-bit rounding moves per element, but a local rounding bound does not bound the relative error of
        # the contraction that follows (cancellation in the sum); no distribution-independent output bound is
        # established. Measured within tolerance on seeds, near-constant and zero-variance rows, magnitudes
        # 1e-2..1e2 and outliers: evidence on samples only.
        found.append(Rewrite("commute_row_scale", new, numerics, note, Guarantee.SAMPLED))
    return found


# ``tanh.approx.f32``'s maximum relative error is 2^-10.987 (PTX ISA), so ``sigmoid(x) = 0.5 * tanh(x / 2) + 0.5``
# moves by at most 2^-12 absolute, and ``silu(x) = x * sigmoid(x)`` by at most |x| * 2^-12 absolute.
_APPROXIMABLE = {"sigmoid": "sigmoid_approx", "silu": "silu_approx"}


def _approximate(prog: Program, fns: set[str]) -> tuple[Program, int]:
    new = _clone(prog)
    hits = 0
    for i, op in enumerate(new.ops):
        if isinstance(op, Map) and op.fn in fns:
            new.ops[i] = dataclasses.replace(op, fn=_APPROXIMABLE[op.fn])
            hits += 1
    return new, hits


def approx_transcendentals(prog: Program) -> list[Rewrite]:
    """``sigmoid`` and ``silu`` -> their ``tanh.approx`` forms (one SFU instruction instead of exp and a reciprocal).

    ``APPROXIMATE_INTRINSIC``. Sigmoid alone: at most 2^-12 absolute per element, below one bf16 rounding of a value
    near 0.5, for every input: ``BOUNDED``. With silu: at most |x| * 2^-12 absolute, but unbounded relative to the
    output where silu(x) tends to 0 (large negative x, where the tanh form cancels): ``SAMPLED``. Either way the
    accuracy check decides on the measured inputs.
    """
    found = []
    sig, n_sig = _approximate(prog, {"sigmoid"})
    if n_sig:
        found.append(
            Rewrite("approx_transcendentals", sig, Numerics.APPROXIMATE_INTRINSIC,
                    f"{n_sig} sigmoid ops on tanh.approx (|error| <= 2^-12)", Guarantee.BOUNDED))
    both, n_both = _approximate(prog, set(_APPROXIMABLE))
    if n_both > n_sig:
        found.append(
            Rewrite("approx_transcendentals", both, Numerics.APPROXIMATE_INTRINSIC,
                    f"{n_both} sigmoid/silu ops on tanh.approx (silu |error| <= |x| * 2^-12)", Guarantee.SAMPLED))
    return found


# Ops worth replacing: each expands to tens of instructions on some target.
_EXPENSIVE = {"erf", "exp", "tanh", "sigmoid", "silu", "div", "rsqrt", "sqrt"}


def _chain(prog: Program, v: str) -> tuple[str, list[Map]] | None:
    """(source, maps) when ``v`` is a function of one 16-bit value alone, element by element."""
    ops: list[Map] = []
    leaves: set[str] = set()
    todo = [v]
    while todo:
        x = todo.pop()
        op = prog.producer(x)
        if any(o.out == x for o in ops) or x in leaves:
            continue
        if x != v and prog.values[x].dtype == torch.bfloat16:
            leaves.add(x)
        elif isinstance(op, Map) and op.inputs:
            ops.append(op)
            todo += op.inputs
        else:
            return None
    if len(leaves) != 1:
        return None
    source = next(iter(leaves))
    if any(prog.values[o.out].axes != prog.values[source].axes for o in ops):
        return None
    order = [op.out for op in prog.ops]
    return source, sorted(ops, key=lambda o: order.index(o.out))


def verified_unary(prog: Program, tables: Callable[[], dict[str, torch.Tensor]]) -> list[Rewrite]:
    """Chains of maps of one bf16 value -> one cheaper function of the target, proved on all 65536 inputs.

    ``tables`` runs each candidate function on the device over every bf16 value. The chain is recognized by its values,
    not by its spelling: whatever ops express GELU, its table is GELU's. A candidate replaces it when it gives the same NaN
    or infinity for the same inputs and, for every finite input, its error is at most one unit in the last place of the exact output or of the input (the change of the
    function between neighboring inputs), or the fp32 rounding error of the chain as written where that is larger.
    """
    new, notes = _clone(prog), []
    chains = {op.out: _chain(prog, op.out) for op in prog.ops if isinstance(op, Map)}
    for v, found in chains.items():
        rounded = prog.values[v].dtype != torch.float32
        if found is None or not any(op.fn in _EXPENSIVE for op in found[1]) or (rounded and found[1][-1].fn == "cast"):
            continue
        # The longest chain only: skip a value that only fp32 ops of the same chain use.
        users = prog.users(v)
        if not rounded and v not in prog.outputs and users and all(prog.values[
                u.out].dtype == torch.float32 and chains.get(u.out) is not None and chains[u.out][0] == found[0]
                                                                   for u in users):
            continue
        name = _match_table(v, *found, tables())
        if name is not None:
            if rounded:
                new.values[f"{v}_fast"] = dataclasses.replace(prog.values[v], name=f"{v}_fast", dtype=torch.float32)
                _replace_op(
                    new, v,
                    [Map(f"{v}_fast", name, (found[0], )),
                     Map(v, "cast", (f"{v}_fast", ), prog.values[v].dtype)])
            else:
                _replace_op(new, v, [Map(v, name, (found[0], ))])
            notes.append(f"{'+'.join(op.fn for op in found[1] if op.fn != 'cast')} -> {name}")
    if not notes:
        return []
    new.prune()
    return [
        Rewrite("verified_unary", new, Numerics.APPROXIMATE_INTRINSIC,
                f"{'; '.join(notes)}, checked on every bf16 input", Guarantee.EXHAUSTIVE)
    ]


def _match_table(v: str, source: str, ops: list[Map], tables: dict[str, torch.Tensor]) -> str | None:
    if not tables:
        return None
    x = every_bf16(next(iter(tables.values())).device)
    signs = torch.Generator(x.device).manual_seed(0)

    def run(rounding: float = 0.0) -> torch.Tensor:
        """The chain in fp64, each op off by a relative ``rounding`` of random sign."""
        env = {source: x.double()}
        for op in ops:
            args = [env[a] if isinstance(a, str) else a for a in op.args]
            fn = (lambda t: t) if op.fn == "cast" else _EVAL_BINARY.get(op.fn) or _EVAL_UNARY[op.fn]
            env[op.out] = fn(*args)
            if rounding and op.fn != "cast":
                sign = 2 * torch.randint(0, 2, x.shape, generator=signs, device=x.device).double() - 1
                env[op.out] = env[op.out] * (1 + rounding * sign)
        return env[v]

    exact = run()
    noise = torch.stack([(run(2.0**-24) - exact).abs() for _ in range(4)]).amax(0)
    finite = x.isfinite() & exact.isfinite()
    order = torch.argsort(x[finite].double())
    y = exact[finite][order]
    step = torch.zeros_like(y)
    slope = (y[1:] - y[:-1]).abs()
    step[1:] = slope
    step[:-1] = torch.maximum(step[:-1], slope)
    ulp = torch.exp2(torch.floor(torch.log2(y.abs().clamp_min(2.0**-126))) - 7)
    # The target flushes subnormal numbers, also those that are then multiplied by the input.
    flush = 2.0**-126 * (1 + x[finite][order].double().abs())
    allowed = torch.maximum(torch.maximum(step, ulp), torch.maximum(noise[finite][order], flush))
    special = ~finite
    for name, table in tables.items():
        got = table.double()[finite][order]
        same = torch.equal(table.double()[special].nan_to_num(1.5, 2.5, -2.5),
                           exact[special].nan_to_num(1.5, 2.5, -2.5))
        if same and bool(((got - y).abs() <= allowed).all()):
            return name
    return None


def every_bf16(device: torch.device | str) -> torch.Tensor:
    return torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.uint16).view(torch.bfloat16)


def uncenter_second_moment(prog: Program, require_rounded_source: bool = True) -> list[Rewrite]:
    """R5: ``mean((x - mean(x))**2) -> max(mean(x * x) - mean(x)**2, 0)`` over the same axes.

    Legality: both means reduce the same fp32 ``x`` over the same axes, and the centered value
    is squared by one ``mul`` of itself. The clamp keeps the identity's codomain (a second
    central moment is never negative). Numerics: ``FP32_REASSOCIATION``, and more than last-bit
    differences: the uncentered form cancels when ``|mean| >> std``, so it needs the accuracy check.

    Every centered second moment over a reduced axis (a variance, LayerNorm, GroupNorm, a
    standard deviation) then depends on reductions of ``x`` alone: both reductions are one
    level, accumulated in one sweep, and a partition of the axis can combine them as partial sums.

    ``require_rounded_source``: offer it only when ``x`` is the fp32 upcast of a 16-bit value. On raw fp32
    rows the cancellation fails measurably (a row of mean 1e3 and std 0.1 fails, the centered form passes).
    A 16-bit source does not establish a lower bound on ``var / mean^2`` either: a row that differs from its
    mean by one ulp in a single element has a variance that shrinks with the row length. The guarantee is
    ``SAMPLED``.
    """
    new = _clone(prog)
    changed = []
    for op in list(new.ops):
        if not (isinstance(op, Reduce) and op.fn == "mean"):
            continue
        sq = new.producer(op.x)
        if not (isinstance(sq, Map) and sq.fn == "mul" and len(sq.args) == 2 and sq.args[0] == sq.args[1]):
            continue
        d = new.producer(sq.args[0])
        if not (isinstance(d, Map) and d.fn == "sub" and all(isinstance(a, str) for a in d.args)):
            continue
        x, m = d.args
        mean = new.producer(m)
        if not (isinstance(mean, Reduce) and mean.fn == "mean" and mean.x == x and mean.axes == op.axes):
            continue
        if any(new.values[v].dtype != torch.float32 for v in (x, m, op.out)):
            continue
        if require_rounded_source and _as_upcast(new, x) is None:
            continue
        xx, raw, mm, diff = (new.fresh(stem) for stem in ("um_xx", "um_raw", "um_mm", "um_diff"))
        for name, like in ((xx, x), (raw, op.out), (mm, m), (diff, op.out)):
            new.values[name] = Value(name, new.values[like].axes, torch.float32)
        _replace_op(new, op.out, [
            Map(xx, "mul", (x, x)),
            Reduce(raw, "mean", xx, op.axes),
            Map(mm, "mul", (m, m)),
            Map(diff, "sub", (raw, mm)),
            Map(op.out, "max", (diff, 0.0)),
        ])
        changed.append(op.out)
    if not changed:
        return []
    _toposort(new)
    new.prune()
    return [
        Rewrite("uncenter_second_moment", new, Numerics.FP32_REASSOCIATION, f"one-pass moments for {changed}",
                Guarantee.SAMPLED)
    ]


def _rounded_contraction(prog: Program, v: str | float | int) -> Contract | None:
    """The contraction behind ``v = fp32(bf16(contract))`` (or ``fp32`` directly) when nothing else reads it."""
    for _ in range(2):
        op = prog.producer(v) if isinstance(v, str) else None
        if not (isinstance(op, Map) and op.fn == "cast") or len(prog.users(v)) != 1 or v in prog.outputs:
            break
        v = op.args[0]
    op = prog.producer(v) if isinstance(v, str) else None
    ok = isinstance(op, Contract) and not op.scales and len(prog.users(v)) == 1 and v not in prog.outputs
    return op if ok else None


def sum_contractions(prog: Program) -> list[Rewrite]:
    """``x + round(a1 @ b1) + round(a2 @ b2) + ...`` -> ``x + (a1 @ b1 + a2 @ b2 + ...)`` in one accumulator.

    Legality: the products have the same output axes and each result has one use, the sum. The gradients that reach
    one residual through several projections (Q, K and V) have this form. ``ROUNDING_POINT_MOVED``: every product
    loses its own 16-bit rounding, so each element is at most those roundings away: ``BOUNDED``.
    """
    new = _clone(prog)
    merged = []
    while True:
        chain: list[tuple[Map, Contract]] = []
        for op in reversed(new.ops):
            chain, cur = [], op
            # Walk an fp32 add chain from its last add down.
            while isinstance(cur, Map) and cur.fn == "add" and new.values[
                    cur.out].dtype == torch.float32 and cur.args[0] != cur.args[1]:
                pick = next(((i, c) for i in (1, 0) for c in [_rounded_contraction(new, cur.args[i])] if c), None)
                if pick is None or (chain and new.values[pick[1].out].axes != new.values[chain[0][1].out].axes):
                    break
                chain.append((cur, pick[1]))
                rest = cur.args[1 - pick[0]]
                nxt = new.producer(rest) if isinstance(rest, str) else None
                if nxt is None or rest in new.outputs or len(new.users(rest)) != 1:
                    break
                cur = nxt
            if len(chain) > 1:
                break
        if len(chain) < 2:
            break
        chain.reverse()
        first, last = chain[0], chain[-1]
        base = next(a for a in first[0].args if _rounded_contraction(new, a) is not first[1])
        head, *more = [c for _, c in chain]
        acc = new.fresh("sum_acc")
        new.values[acc] = Value(acc, new.values[head.out].axes, torch.float32)
        terms = tuple((c.lhs, c.rhs, c.reduce_axes[0]) for c in more) + tuple(t for c in (head, *more) for t in c.terms)
        merged.append(f"{len(chain)} products into {last[0].out}")
        _replace_op(new, last[0].out, [
            Contract(acc, head.lhs, head.rhs, head.reduce_axes, terms=terms),
            Map(last[0].out, "add", (base, acc)),
        ])
        new.prune()
    if not merged:
        return []
    _toposort(new)
    return [Rewrite("sum_contractions", new, Numerics.ROUNDING_POINT_MOVED, "; ".join(merged), Guarantee.BOUNDED)]


def rematerialize(prog: Program) -> Program:
    """Recompute, in every tile that reads them, the maps that depend on a reduction only through vectors.

    ``xhat = (x - mean) * rstd`` read by a later contraction's epilogue is an [m, n] value of the size of its
    source; ``x``, ``mean`` and ``rstd`` cost less HBM traffic. Exact: each user gets the same ops. Only values
    with no contraction upstream are cloned, and only for users that have one.
    """
    new = _clone(prog)
    near: dict[str, bool] = dict.fromkeys(new.inputs, False)
    reduced: dict[str, bool] = dict.fromkeys(new.inputs, False)
    for op in new.ops:
        near[op.out] = isinstance(op, Contract) or any(near[i] for i in op.inputs)
        reduced[op.out] = isinstance(op, Reduce) or any(reduced[i] for i in op.inputs)
    tile = {
        op.out
        for op in new.ops
        if isinstance(op, Map) and not near[op.out] and reduced[op.out] and len(new.values[op.out].axes) == 2
    }
    clones: dict[str, str] = {}

    def clone(v: str, out: list) -> str:
        """``v`` recomputed from inputs and vectors; a vector or an input is read as it is."""
        op = new.producer(v)
        if v in clones or not isinstance(op, Map) or len(new.values[v].axes) < 2:
            return clones.get(v, v)
        args = tuple(clone(a, out) if isinstance(a, str) else a for a in op.args)
        name = new.fresh(f"re_{v}_")
        new.values[name] = dataclasses.replace(new.values[v], name=name)
        out.append(dataclasses.replace(op, out=name, args=args))
        clones[v] = name
        return name

    ops = []
    for op in new.ops:
        if isinstance(op, (Map, Reduce)) and near[op.out] and any(i in tile for i in op.inputs):
            made: list = []
            if isinstance(op, Map):
                args = tuple(clone(a, made) if a in tile else a for a in op.args)
                op = dataclasses.replace(op, args=args)
            else:
                op = dataclasses.replace(op, x=clone(op.x, made))
            ops += made
        ops.append(op)
    new.ops = ops
    new.remat = {c for v, c in clones.items()}
    new.prune()
    new.remat &= {op.out for op in new.ops}
    return new


def _toposort(prog: Program) -> None:
    done = set(prog.inputs)
    pending = list(prog.ops)
    order = []
    while pending:
        for i, op in enumerate(pending):
            if all(a in done for a in op.inputs):
                order.append(op)
                done.add(op.out)
                pending.pop(i)
                break
        else:
            raise ValueError("cycle in program")
    prog.ops = order


def explicit_accumulator_cast(prog: Program) -> Program:
    """``c[bf16] = contract(...)`` -> ``acc[fp32] = contract(...); c = cast(acc)``.

    Exact: ATen accumulates a 16-bit matmul in fp32 and rounds once; this
    makes that rounding point an explicit op that epilogues can see.
    """
    prog = _clone(prog)
    for c in prog.contracts():
        v = prog.values[c.out]
        if v.dtype == torch.float32:
            continue
        acc = prog.fresh("acc")
        prog.values[acc] = Value(acc, v.axes, torch.float32)
        _replace_op(prog, c.out, [dataclasses.replace(c, out=acc), Map(c.out, "cast", (acc, ), v.dtype)])
    return prog


def owner_computes(prog: Program, rank: Callable[[str], int]) -> list[Rewrite]:
    """``all_reduce`` -> ``reduce_scatter``, the row-local ops after it on this rank's rows only, and an ``all_gather``
    of the values that are needed in full.

    Every rank computes the same rows from the same sum, so each row needs one owner; a value moves back only where a
    contraction or an output reads all of it. Exact: an all-reduce is a reduce-scatter followed by an all-gather, and
    a map or a row reduction of gathered rows is the gather of the maps. Two programs, because gathering is a choice:

    * ``gather late``: each needed value is gathered where it is needed, after as many row-local ops as possible;
    * ``gather once``: a needed value that follows from another one is recomputed from the gathered one, which moves
      less data between ranks and computes more.
    """
    sums = [e for e in prog.exchanges() if e.kind == "all_reduce"]
    if not sums:
        return []
    found = []
    for once in (False, True):
        new = _clone(prog)
        # value -> its shard; the values that must exist in full; the shard axis of each row axis.
        shard: dict[str, str] = {}
        local: dict[str, str] = {}
        ops: list = []
        parts, group = sums[0].parts, sums[0].group

        def add(v: str, stem: str) -> str:
            name = new.fresh(f"{stem}_own")
            val = new.values[v]
            new.values[name] = dataclasses.replace(val, name=name, axes=tuple(local.get(a, a) for a in val.axes))
            return name

        def operand(v: str) -> str | None:
            """``v`` on this rank's rows, if it can be had without another exchange."""
            if v in shard:
                return shard[v]
            if not any(a in local for a in new.values[v].axes):
                return v
            if v not in new.inputs or v in new.views or new.input_layouts[v][0] not in local or \
                    new.tensor_dims[v] != tuple(range(len(new.values[v].axes))):
                return None
            name = add(v, v)
            rows = new.axes[new.values[name].axes[0]]
            first = rank(group) * rows
            new.inputs.append(name)
            new.views[name], new.row_ranges[name] = v, (first, first + rows)
            new.input_layouts[name] = new.values[name].axes
            new.tensor_dims[name] = new.tensor_dims[v]
            new.input_shapes[name] = (rows, *new.input_shapes[v][1:])
            shard[v] = name
            return name

        for op in new.ops:
            if isinstance(op, Exchange) and op.kind == "all_reduce" and (op.parts, op.group) == (parts, group):
                m = new.values[op.x].axes[0]
                # A shard of one row would lose its row axis.
                if new.axes[m] % parts or new.axes[m] < 2 * parts:
                    return []
                if m not in local:
                    local[m] = new.fresh(f"{m}_own")
                    new.axes[local[m]] = new.axes[m] // parts
                shard[op.out] = add(op.out, op.out)
                ops.append(dataclasses.replace(op, out=shard[op.out], kind="reduce_scatter"))
                continue
            if isinstance(op, (Map, Reduce)) and any(
                    i in shard and i not in new.inputs
                    for i in op.inputs) and not (isinstance(op, Reduce) and any(a in local for a in op.axes)):
                have = {i: operand(i) for i in op.inputs}
                if all(have.values()):
                    shard[op.out] = add(op.out, op.out)
                    if isinstance(op, Map):
                        args = tuple(have[a] if isinstance(a, str) else a for a in op.args)
                        ops.append(dataclasses.replace(op, out=shard[op.out], args=args))
                    else:
                        ops.append(dataclasses.replace(op, out=shard[op.out], x=have[op.x]))
                    continue
            ops.append(op)
        made = {op.out for op in ops}
        needed = [
            v for v in shard
            if v not in new.inputs and v not in made and (v in new.outputs or any(v in op.inputs for op in ops))
        ]
        gathered: set[str] = set()
        for v in needed:
            again = _recompute(prog, v, gathered | set(prog.inputs)) if once else None
            back = again if again is not None else [Exchange(v, "all_gather", shard[v], parts, group)]
            back = [op for op in back if not any(op.out == o.out for o in ops)]
            gathered.add(v)
            after = max(i for i, op in enumerate(ops) if op.out == shard[v] or op.out in gathered) + 1
            ops[after:after] = back
        new.ops = ops
        new.prune()
        used = {a for v in new.values.values() for a in v.axes}
        new.axes = {a: s for a, s in new.axes.items() if a in used}
        if once and found and [str(op) for op in new.ops] == [str(op) for op in found[0].program.ops]:
            break
        found.append(
            Rewrite("owner_computes", new, Numerics.EXACT,
                    f"{len(sums)} all-reduces on their owners' rows, gather {'once' if once else 'late'}"))
    return found


def _recompute(prog: Program, v: str, have: set[str]) -> list | None:
    """The maps and row reductions that compute ``v`` from values in ``have``, or None. It must start from a computed
    value: recomputing from the inputs alone would repeat the all-reduce."""
    need, out = [v], []
    while need:
        x = need.pop()
        op = prog.producer(x)
        if x in have or any(o.out == x for o in out):
            continue
        if not isinstance(op, (Map, Reduce)):
            return None
        out.append(op)
        need += op.inputs
    order = [op.out for op in prog.ops]
    return sorted(out, key=lambda op: order.index(op.out))


def canonicalize(prog: Program) -> Program:
    """Exact rewrites that every strategy starts from."""
    return explicit_accumulator_cast(fold_upcast_operands(prog))
