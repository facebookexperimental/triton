"""Logical dataflow view: an ATen FX graph as a named-axis tensor program.

Three things are kept apart:

* **Iteration domain**: every op that combines operands (a ``Contract``, a ``Map`` of several tensors) gets
  its own axes: the output axes, plus the reduction axis of a contraction.
* **Operand indexing**: each operand dimension is *aligned* with one axis of that domain (ATen broadcasting,
  the contraction's m, n and k positions).
* **Axis identity**: an alignment unifies the domain axis with the operand's axis unless that would give one
  value the same axis twice; ``x[m, k] * (x @ w)[m, n]`` with ``k == n`` aligns ``x``'s ``k`` with the
  product's ``n`` but keeps them distinct. Such a use reads the input through a *view*: a leaf value with
  its own axes over the same storage (``Program.views``). A computed value cannot be re-indexed and is
  rejected.

Axis identity is what later views bind tiles to: GEMM1's output axis and GEMM2's reduction axis are the same
axis. Layout views (transpose, permute, expand, unsqueeze) are relabelings, not ops. Casts stay explicit
``Map("cast")`` ops: they are the rounding points that a rewrite must preserve or report.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
import torch.fx

aten = torch.ops.aten

Scalar = int | float | bool


@dataclasses.dataclass(frozen=True)
class Value:
    name: str
    axes: tuple[str, ...]
    dtype: torch.dtype


# Block-scaled operand format of a scaled contraction: E4M3 data, one E8M0 scale per 32 values along the
# reduction axis, scales in cuBLAS's blocked layout (``SWIZZLE_32_4_4``: 512-byte atoms of 128 rows x 4 scales).
MX_E4M3_E8M0_32_BLOCKED = "mx:e4m3:e8m0:32:blocked"
MX_BLOCK = 32


@dataclasses.dataclass(frozen=True)
class Contract:
    """``out[out_axes] = sum_{reduce_axes} lhs * rhs``, accumulated in fp32.

    A scaled contraction (``scale_format`` set) multiplies decoded operands: each operand value is its data
    times the scale of its 32-value block along the reduction axis (``scales`` = (lhs scale, rhs scale))."""

    out: str
    lhs: str
    rhs: str
    reduce_axes: tuple[str, ...]
    scales: tuple[str, str] | None = None
    scale_format: str = ""
    # Further products added into the same accumulator, each (lhs, rhs, its own reduction axis).
    terms: tuple[tuple[str, str, str], ...] = ()

    @property
    def inputs(self) -> tuple[str, ...]:
        return (self.lhs, self.rhs) + (self.scales or ()) + tuple(v for t in self.terms for v in t[:2])


@dataclasses.dataclass(frozen=True)
class Map:
    """Pointwise op over the union of its operands' axes."""

    out: str
    fn: str
    args: tuple[str | Scalar, ...]
    dtype: torch.dtype | None = None

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(a for a in self.args if isinstance(a, str))


@dataclasses.dataclass(frozen=True)
class Reduce:
    out: str
    fn: str
    x: str
    axes: tuple[str, ...]

    @property
    def inputs(self) -> tuple[str, ...]:
        return (self.x, )


@dataclasses.dataclass(frozen=True)
class Exchange:
    """A collective over the ``parts`` ranks of ``group``: every rank runs the same Program on its own values, and an
    exchange is the only op whose result depends on other ranks'. ``x`` and ``out`` are [rows, ...] values:

    * ``all_reduce``: the elementwise sum over the ranks;
    * ``reduce_scatter``: rank ``r`` gets rows ``[r * m, (r + 1) * m)`` of that sum;
    * ``all_gather``: the ranks' rows, concatenated in rank order.

    A sum is accumulated in fp32 and rounded once to the value's dtype; like a contraction's, its order is
    unspecified, so a sum over ranks is a reduction whose terms live in other GPUs' memory."""

    out: str
    kind: str
    x: str
    parts: int
    group: str

    @property
    def inputs(self) -> tuple[str, ...]:
        return (self.x, )


Op = Contract | Map | Reduce | Exchange


@dataclasses.dataclass
class Program:
    axes: dict[str, int]
    values: dict[str, Value]
    inputs: list[str]
    outputs: list[str]
    ops: list[Op]
    # Physical HBM axis order of each input, outermost first.
    input_layouts: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # For each input and output: the tensor dim that holds each of the value's axes.
    tensor_dims: dict[str, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    # ATen shape of each output tensor, size-1 dims included.
    output_shapes: dict[str, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    # Outputs the caller allocates: trailing ``run`` arguments, in this order.
    out_args: tuple[str, ...] = ()
    # Caller-allocated [m, n] outputs whose rows are the first two dims of a [m / split, split, n] buffer with
    # any strides (a slice of a concatenation): value -> split. Pointer stores only.
    row_splits: dict[str, int] = dataclasses.field(default_factory=dict)
    # ATen shape and dtype each input was traced with: the specialization the launcher guards.
    input_shapes: dict[str, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    # Input views: a leaf value (listed in ``inputs``) that reads another input's storage under its own axes.
    views: dict[str, str] = dataclasses.field(default_factory=dict)
    # Views of a range of the source's rows (its leading dim): view -> (first row, end row). A rank's shard of an input
    # that every rank holds, so these Programs differ from rank to rank.
    row_ranges: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    # Maps every tile that uses them recomputes although they depend on a reduction: their leaves are inputs and
    # row vectors (``rewrite.rematerialize``). Empty: such values are read from HBM.
    remat: set[str] = dataclasses.field(default_factory=set)
    # Maps of inputs that one kernel computes and every other reads from HBM, because reading the input again is
    # expensive (a sum over ranks: ``comm``).
    pinned: set[str] = dataclasses.field(default_factory=set)

    @property
    def signature(self) -> list[str]:
        """The inputs a caller passes, in order (views excluded)."""
        return [n for n in self.inputs if n not in self.views]

    def producer(self, name: str) -> Op | None:
        for op in self.ops:
            if op.out == name:
                return op
        return None

    def users(self, name: str) -> list[Op]:
        return [op for op in self.ops if name in op.inputs]

    def contracts(self) -> list[Contract]:
        return [op for op in self.ops if isinstance(op, Contract)]

    def exchanges(self) -> list[Exchange]:
        return [op for op in self.ops if isinstance(op, Exchange)]

    def fresh(self, stem: str) -> str:
        i = 0
        while f"{stem}{i}" in self.values:
            i += 1
        return f"{stem}{i}"

    def prune(self) -> None:
        """Drop ops whose result reaches no output."""
        live = set(self.outputs)
        kept = []
        for op in reversed(self.ops):
            if op.out in live:
                kept.append(op)
                live.update(op.inputs)
        self.ops = kept[::-1]
        self.values = {k: v for k, v in self.values.items() if k in live or k in self.inputs}

    def pretty(self) -> str:
        lines = ["axes: " + ", ".join(f"{a}={s}" for a, s in self.axes.items())]
        for name in self.inputs:
            v = self.values[name]
            src = f" = view of {self.views[name]}" if name in self.views else ""
            src += "[{}:{}]".format(*self.row_ranges[name]) if name in self.row_ranges else ""
            lines.append(f"in  {name}[{','.join(v.axes)}] {v.dtype}{src}")
        for op in self.ops:
            v = self.values[op.out]
            head = f"{op.out}[{','.join(v.axes)}] {v.dtype} = "
            if isinstance(op, Contract):
                more = "".join(f" + ({a}, {b}; sum {k})" for a, b, k in op.terms)
                lines.append(head + f"contract({op.lhs}, {op.rhs}; sum {','.join(op.reduce_axes)}){more}")
            elif isinstance(op, Map):
                lines.append(head + f"{op.fn}({', '.join(map(str, op.args))})")
            elif isinstance(op, Exchange):
                lines.append(head + f"{op.kind}({op.x}; {op.parts} ranks)")
            else:
                lines.append(head + f"{op.fn}({op.x}; {','.join(op.axes)})")
        lines.append("out " + ", ".join(self.outputs))
        return "\n".join(lines)


def sizes_at(prog: Program, shapes: Sequence[Sequence[int]]) -> dict[str, int]:
    """The axis sizes that give the Program's inputs ``shapes``."""
    sizes: dict[str, int] = {}
    for name, shape in zip(prog.signature, shapes, strict=True):
        traced = prog.input_shapes[name]
        if len(shape) != len(traced) or any((a == 1) != (b == 1) or b == 0 for a, b in zip(traced, shape)):
            raise NotImplementedError(f"{name}: {tuple(shape)} broadcasts differently from {tuple(traced)}")
        for axis, dim in zip(prog.values[name].axes, prog.tensor_dims[name]):
            if sizes.setdefault(axis, int(shape[dim])) != shape[dim]:
                raise NotImplementedError(f"{name}: dim {dim} is {shape[dim]}, another operand has {sizes[axis]}")
    return sizes


def resize(prog: Program, sizes: dict[str, int]) -> Program:
    """The same computation over other axis sizes."""
    if prog.exchanges() or prog.row_ranges or prog.row_splits:
        raise NotImplementedError("sizes are fixed where ranks or buffers split them")

    def at(shapes: dict[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
        out = {}
        for name, shape in shapes.items():
            new = list(shape)
            for axis, dim in zip(prog.values[name].axes, prog.tensor_dims[name]):
                new[dim] = sizes.get(axis, shape[dim])
            out[name] = tuple(new)
        return out

    return dataclasses.replace(prog, axes={a: sizes.get(a, n)
                                           for a, n in prog.axes.items()}, input_shapes=at(prog.input_shapes),
                               output_shapes=at(prog.output_shapes))


def rename(prog: Program, values: dict[str, str], axes: dict[str, str]) -> Program:
    """The same Program under other value and axis names; names not listed stay."""

    def v(name: Any) -> Any:
        return values.get(name, name) if isinstance(name, str) else name

    def ax(names: Iterable[str]) -> tuple[str, ...]:
        return tuple(axes.get(a, a) for a in names)

    ops: list[Op] = []
    for op in prog.ops:
        if isinstance(op, Contract):
            scales = tuple(v(s) for s in op.scales) if op.scales else op.scales
            terms = tuple((v(a), v(b), axes.get(k, k)) for a, b, k in op.terms)
            ops.append(
                dataclasses.replace(op, out=v(op.out), lhs=v(op.lhs), rhs=v(op.rhs), reduce_axes=ax(op.reduce_axes),
                                    scales=scales, terms=terms))
        elif isinstance(op, Map):
            ops.append(dataclasses.replace(op, out=v(op.out), args=tuple(v(a) for a in op.args)))
        elif isinstance(op, Reduce):
            ops.append(dataclasses.replace(op, out=v(op.out), x=v(op.x), axes=ax(op.axes)))
        else:
            ops.append(dataclasses.replace(op, out=v(op.out), x=v(op.x)))
    return dataclasses.replace(prog, axes={axes.get(a, a): s
                                           for a, s in prog.axes.items()},
                               values={v(n): Value(v(n), ax(x.axes), x.dtype)
                                       for n, x in prog.values.items()
                                       }, inputs=[v(n) for n in prog.inputs], outputs=[v(n) for n in prog.outputs],
                               ops=ops, input_layouts={v(n): ax(x)
                                                       for n, x in prog.input_layouts.items()},
                               tensor_dims={v(n): x
                                            for n, x in prog.tensor_dims.items()},
                               output_shapes={v(n): x
                                              for n, x in prog.output_shapes.items()
                                              }, input_shapes={v(n): x
                                                               for n, x in prog.input_shapes.items()
                                                               }, views={v(n): v(x)
                                                                         for n, x in prog.views.items()},
                               row_ranges={v(n): x
                                           for n, x in prog.row_ranges.items()
                                           }, row_splits={v(n): x
                                                          for n, x in prog.row_splits.items()
                                                          }, out_args=tuple(v(n) for n in prog.out_args),
                               remat={v(n)
                                      for n in prog.remat}, pinned={v(n)
                                                                    for n in prog.pinned})


def canonical_names(prog: Program) -> tuple[dict[str, str], dict[str, str]]:
    """Names by position, for values and axes: Programs that compute the same thing on other tensors become equal."""
    values = {n: f"i{i}" for i, n in enumerate(prog.inputs)}
    values.update({op.out: f"t{i}" for i, op in enumerate(prog.ops)})
    axes: dict[str, str] = {}
    for n in values:
        for a in prog.values[n].axes:
            axes.setdefault(a, f"x{len(axes)}")
    for op in prog.contracts():
        for a in op.reduce_axes:
            axes.setdefault(a, f"x{len(axes)}")
    return values, axes


class _AxisSet:
    """Union-find over axis ids."""

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.size: list[int] = []

    def new(self, size: int) -> int:
        self.parent.append(len(self.parent))
        self.size.append(size)
        return len(self.parent) - 1

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def snapshot(self) -> list[int]:
        return list(self.parent)

    def restore(self, parent: list[int]) -> None:
        self.parent = parent

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] != self.size[rb]:
            raise ValueError(f"cannot unify axes of size {self.size[ra]} and {self.size[rb]}")
        self.parent[max(ra, rb)] = min(ra, rb)


# A traced tensor: one axis id per dim, None for a broadcast (size-1) dim.
_Dims = list[int | None]

_POINTWISE = {
    aten.add.Tensor: "add",
    aten.sub.Tensor: "sub",
    aten.mul.Tensor: "mul",
    aten.div.Tensor: "div",
    aten.rsqrt.default: "rsqrt",
    aten.sqrt.default: "sqrt",
    aten.sigmoid.default: "sigmoid",
    aten.relu.default: "relu",
    aten.neg.default: "neg",
    aten.exp.default: "exp",
    aten.erf.default: "erf",
    aten.tanh.default: "tanh",
    aten.silu.default: "silu",
    aten.add.Scalar: "add",
    aten.sub.Scalar: "sub",
    aten.mul.Scalar: "mul",
    aten.div.Scalar: "div",
}
_ALPHA = {aten.add.Tensor, aten.sub.Tensor, aten.add.Scalar, aten.sub.Scalar}
_IDENTITY = {aten.clone.default, aten.contiguous.default, aten.detach.default, aten.alias.default}


@dataclasses.dataclass(frozen=True)
class _Align:
    """Operand ``arg`` (a raw-op key: ``lhs``, ``rhs`` or an ``args`` index) of op ``op`` has its dim ``dim``
    indexed by the op's domain axis ``axis``."""

    op: int
    arg: str | int
    dim: int
    axis: int


class _Builder:

    def __init__(self) -> None:
        self.ax = _AxisSet()
        self.dims: dict[str, _Dims] = {}
        self.dtypes: dict[str, torch.dtype] = {}
        self.raw_ops: list[tuple[str, Any]] = []
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self.counter = 0
        self.aligns: list[_Align] = []
        # Layout aliases (transpose, view, ...): name -> source name.
        self.alias_of: dict[str, str] = {}
        self.views: dict[str, str] = {}

    def fresh(self) -> str:
        self.counter += 1
        return f"v{self.counter}"

    def add_input(self, name: str, t: torch.Tensor) -> None:
        self.dims[name] = [self.ax.new(s) if s != 1 else None for s in t.shape]
        self.dtypes[name] = t.dtype
        self.inputs.append(name)

    def emit(self, kind: str, name: str, dims: _Dims, dtype: torch.dtype, **kw: Any) -> str:
        self.dims[name] = dims
        self.dtypes[name] = dtype
        self.raw_ops.append((kind, dict(out=name, **kw)))
        return name

    def _align(self, axis: int, arg: str | int, operand: str, dim: int) -> None:
        if self.ax.size[axis] != self.ax.size[self.dims[operand][dim]]:
            raise ValueError(f"cannot align axes of size {self.ax.size[axis]} and "
                             f"{self.ax.size[self.dims[operand][dim]]}")
        self.aligns.append(_Align(len(self.raw_ops), arg, dim, axis))

    def broadcast(self, operands: Sequence[tuple[str | int, str]], dims_of: Callable[[str], _Dims] | None = None,
                  offset: int = 0) -> _Dims:
        """Fresh domain axes for an elementwise op over ``operands`` ((arg key, value) pairs), each operand
        dim aligned to the domain axis ATen broadcasting puts it on."""
        dims_of = dims_of or (lambda v: self.dims[v])
        rank = max(len(dims_of(v)) for _, v in operands)
        out: _Dims = [None] * rank
        for arg, v in operands:
            d = dims_of(v)
            for i, a in enumerate(d, start=rank - len(d)):
                if a is None:
                    continue
                if out[i] is None:
                    out[i] = self.ax.new(self.ax.size[a])
                self._align(out[i], arg, v, i - (rank - len(d)) + offset)
        return out

    def contract(self, name: str, lhs: str, rhs: str, dtype: torch.dtype) -> str:
        ld, rd = self.dims[lhs], self.dims[rhs]
        if len(ld) < 2 or len(rd) < 2:
            raise NotImplementedError("contractions need rank >= 2 operands")
        if ld[-1] is None or rd[-2] is None:
            raise NotImplementedError("size-1 contraction axis")
        k = self.ax.new(self.ax.size[ld[-1]])
        self._align(k, "lhs", lhs, len(ld) - 1)
        self._align(k, "rhs", rhs, len(rd) - 2)
        batch = self.broadcast([("lhs", lhs), ("rhs", rhs)], lambda v: self.dims[v][:-2])
        mn = []
        for arg, v, dim in (("lhs", lhs, len(ld) - 2), ("rhs", rhs, len(rd) - 1)):
            a = self.dims[v][dim]
            if a is None:
                mn.append(None)
                continue
            mn.append(self.ax.new(self.ax.size[a]))
            self._align(mn[-1], arg, v, dim)
        return self.emit("contract", name, batch + mn, dtype, lhs=lhs, rhs=rhs, reduce=[k])


def _norm_dims(dims: Sequence[int], rank: int) -> list[int]:
    return [d % rank for d in dims]


# Keyword arguments each op may carry and the values the Program models; any other kwarg is rejected.
_KWARGS: dict[Any, dict[str, Callable[[Any], bool]]] = {
    aten._to_copy.default: {
        "dtype": lambda v: True, "layout": lambda v: v in (None, torch.strided), "device": lambda v: True,
        "memory_format": lambda v: v in (None, torch.preserve_format, torch.contiguous_format), "pin_memory":
        lambda v: not v, "non_blocking": lambda v: True
    },
    aten.mean.dim: {"dtype": lambda v: v is None},
    aten.var_mean.correction: {"dim": lambda v: True, "correction": lambda v: True, "keepdim": lambda v: True},
    aten.sum.dim_IntList: {"dtype": lambda v: v in (None, torch.float32)},
    aten.add.Tensor: {"alpha": lambda v: v == 1},
    aten.sub.Tensor: {"alpha": lambda v: v == 1},
    aten.add.Scalar: {"alpha": lambda v: v == 1},
    aten.sub.Scalar: {"alpha": lambda v: v == 1},
    aten.addmm.default: {"beta": lambda v: v == 1, "alpha": lambda v: v == 1},
    aten.baddbmm.default: {"beta": lambda v: v == 1, "alpha": lambda v: v == 1},
    aten.clone.default: {"memory_format": lambda v: v in (None, torch.preserve_format, torch.contiguous_format)},
    aten._scaled_mm.default: {
        "bias": lambda v: True, "scale_result": lambda v: v is None, "out_dtype": lambda v: True, "use_fast_accum":
        lambda v: not v
    },
}

_SCALED_MM_ARGS = ("self", "mat2", "scale_a", "scale_b", "bias", "scale_result", "out_dtype", "use_fast_accum")


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _scaled_mm(b: _Builder, name: str, args: list[Any], kwargs: dict[str, Any]) -> str:
    """``_scaled_mm`` with MX block scaling: a scaled contraction accumulated in fp32, then the optional bias
    (added in fp32) and one rounding to ``out_dtype``. Only E4M3 data with E8M0 scales per 32 values along k,
    in the blocked layout, is modeled; every other recipe is rejected by name."""
    a = {**dict(zip(_SCALED_MM_ARGS, args)), **kwargs}
    bias = a.get("bias")
    out_dtype = a.get("out_dtype")
    if a.get("scale_result") is not None or a.get("use_fast_accum"):
        raise NotImplementedError("_scaled_mm: scale_result and use_fast_accum are not modeled")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise NotImplementedError(f"_scaled_mm: out_dtype must be bf16 or fp32, got {out_dtype}")
    lhs, rhs, sa, sb = a["self"], a["mat2"], a["scale_a"], a["scale_b"]
    if (b.dtypes[lhs], b.dtypes[rhs]) != (torch.float8_e4m3fn, torch.float8_e4m3fn):
        raise NotImplementedError(f"_scaled_mm: E4M3 operands only, got {b.dtypes[lhs]} x {b.dtypes[rhs]}")
    if (b.dtypes[sa], b.dtypes[sb]) != (torch.float8_e8m0fnu, torch.float8_e8m0fnu):
        raise NotImplementedError("_scaled_mm: E8M0 block scales only (tensor-wise and row-wise scaling are not "
                                  "modeled)")
    ld, rd = b.dims[lhs], b.dims[rhs]
    if len(ld) != 2 or len(rd) != 2 or None in ld or None in rd:
        raise NotImplementedError("_scaled_mm: rank-2 operands without size-1 dims")
    m, k, n = (b.ax.size[x] for x in (ld[0], ld[1], rd[1]))
    if k % (4 * MX_BLOCK):
        raise NotImplementedError(f"_scaled_mm: k={k} must be a multiple of 128 (whole blocked-scale atoms)")
    for s, rows in ((sa, m), (sb, n)):
        if _source(b, s) not in b.inputs:
            raise NotImplementedError(f"_scaled_mm: scale {s} must be a graph input")
        numel = 1
        for x in b.dims[s]:
            numel *= b.ax.size[x] if x is not None else 1
        want = _round_up(rows, 128) * _round_up(k // MX_BLOCK, 4)
        if numel != want:
            raise NotImplementedError(f"_scaled_mm: scale {s} has {numel} elements; the blocked layout of a "
                                      f"[{rows}, {k}] operand has {want}")
    acc = b.contract(name, lhs, rhs, torch.float32)
    b.raw_ops[-1][1].update(scales=[sa, sb], format=MX_E4M3_E8M0_32_BLOCKED)
    if bias is not None:
        if b.dtypes[bias] != torch.float32:
            bias = b.emit("map", b.fresh(), list(b.dims[bias]), torch.float32, fn="cast", args=[bias])
        acc = b.emit("map", b.fresh(), b.broadcast([(0, acc), (1, bias)]), torch.float32, fn="add", args=[acc, bias])
    if out_dtype == torch.float32:
        return acc
    return b.emit("map", b.fresh(), list(b.dims[acc]), out_dtype, fn="cast", args=[acc])


def _handle(b: _Builder, node: torch.fx.Node, env: dict[torch.fx.Node, Any]) -> Any:
    t = node.target
    if t is operator.getitem:
        return env[node.args[0]][node.args[1]]
    for k, v in node.kwargs.items():
        if not _KWARGS.get(t, {}).get(k, lambda _: False)(v):
            raise NotImplementedError(f"{t}: unsupported argument {k}={v!r}")
    args = [env[a] if isinstance(a, torch.fx.Node) else a for a in node.args]
    meta = node.meta.get("val")
    out_dtype = meta.dtype if isinstance(meta, torch.Tensor) else None
    name = b.fresh()

    if t in _IDENTITY or str(t) == "_c10d_functional.wait_tensor.default":
        return args[0]
    if getattr(t, "namespace", "") == "_c10d_functional":
        return _exchange(b, name, str(t).split(".")[1], args, out_dtype)
    if t == torch.ops.prims.convert_element_type.default:
        return b.emit("map", name, list(b.dims[args[0]]), args[1], fn="cast", args=[args[0]])
    if t == aten._to_copy.default:
        x = args[0]
        if isinstance(meta, torch.Tensor) and meta.device != node.args[0].meta["val"].device:
            raise NotImplementedError("_to_copy across devices")
        return b.emit("map", name, list(b.dims[x]), node.kwargs.get("dtype", b.dtypes[x]), fn="cast", args=[x])
    if t in (aten.t.default, aten.transpose.int, aten.permute.default):
        x = args[0]
        d = list(b.dims[x])
        if t == aten.t.default:
            perm = list(range(len(d)))[::-1]
        elif t == aten.transpose.int:
            i, j = _norm_dims(args[1:3], len(d))
            perm = list(range(len(d)))
            perm[i], perm[j] = perm[j], perm[i]
        else:
            perm = _norm_dims(args[1], len(d))
        b.dims[name] = [d[p] for p in perm]
        b.dtypes[name] = b.dtypes[x]
        b.raw_ops.append(("alias", dict(out=name, x=x)))
        b.alias_of[name] = x
        return name
    if t == aten.squeeze.dim:
        x = args[0]
        d = list(b.dims[x])
        i = args[1] % len(d)
        if d[i] is not None:
            raise NotImplementedError(f"{t}: only size-1 dims are supported")
        del d[i]
        b.dims[name], b.dtypes[name] = d, b.dtypes[x]
        b.raw_ops.append(("alias", dict(out=name, x=x)))
        b.alias_of[name] = x
        return name
    if t == aten.unsqueeze.default:
        x = args[0]
        d = list(b.dims[x])
        d.insert(args[1] % (len(d) + 1), None)
        b.dims[name], b.dtypes[name] = d, b.dtypes[x]
        b.raw_ops.append(("alias", dict(out=name, x=x)))
        b.alias_of[name] = x
        return name
    if t in (aten.view.default, aten._unsafe_view.default, aten.reshape.default, aten.expand.default):
        x = args[0]
        src = [s for s in meta.shape if s != 1] if meta is not None else None
        d = [a for a in b.dims[x] if a is not None]
        if src is None or [b.ax.size[b.ax.find(a)] for a in d] != list(src):
            raise NotImplementedError(f"{t}: only views that add or drop size-1 dims are supported")
        it = iter(d)
        b.dims[name] = [next(it) if s != 1 else None for s in meta.shape]
        b.dtypes[name] = b.dtypes[x]
        b.raw_ops.append(("alias", dict(out=name, x=x)))
        b.alias_of[name] = x
        return name
    if t in (aten.mm.default, aten.bmm.default, aten.matmul.default):
        return b.contract(name, args[0], args[1], out_dtype)
    if t == aten._scaled_mm.default:
        return _scaled_mm(b, name, args,
                          {k: env[v] if isinstance(v, torch.fx.Node) else v
                           for k, v in node.kwargs.items()})
    if t in (aten.addmm.default, aten.baddbmm.default):
        beta = node.kwargs.get("beta", args[3] if len(args) > 3 else 1)
        alpha = node.kwargs.get("alpha", args[4] if len(args) > 4 else 1)
        if beta != 1 or alpha != 1:
            raise NotImplementedError(f"{t} with beta={beta}, alpha={alpha}")
        # ATen rounds once: out = round(acc_fp32 + bias), so the add runs in fp32 before a single cast.
        mm = b.contract(name, args[1], args[2], torch.float32)
        bias = b.emit("map", b.fresh(), list(b.dims[args[0]]), torch.float32, fn="cast", args=[args[0]])
        added = b.emit("map", b.fresh(), b.broadcast([(0, mm), (1, bias)]), torch.float32, fn="add", args=[mm, bias])
        return b.emit("map", b.fresh(), list(b.dims[added]), out_dtype, fn="cast", args=[added])
    if t == aten.pow.Tensor_Scalar and args[1] == 2:
        x = args[0]
        return b.emit("map", name, list(b.dims[x]), out_dtype, fn="mul", args=[x, x])
    if t in _POINTWISE:
        if t in _ALPHA:
            alpha = node.kwargs.get("alpha", args[2] if len(args) > 2 else 1)
            if alpha != 1:
                raise NotImplementedError(f"{t} with alpha={alpha}")
            args = args[:2]
        dims = b.broadcast([(i, a) for i, a in enumerate(args) if isinstance(a, str)])
        return b.emit("map", name, dims, out_dtype, fn=_POINTWISE[t], args=list(args))
    if t in (aten.mean.dim, aten.sum.dim_IntList):
        keepdim = len(args) > 2 and args[2]
        x = args[0]
        if node.kwargs.get("dtype") is not None and b.dtypes[x] != out_dtype:
            # sum(x, dtype=d) converts x to d before accumulating.
            x = b.emit("map", b.fresh(), list(b.dims[x]), out_dtype, fn="cast", args=[x])
        return _reduce(b, name, "mean" if t == aten.mean.dim else "sum", x, args[1], keepdim, out_dtype)
    if t == aten.var_mean.correction:
        # Kept as two reductions, the second over the centered square: the form the composition rules know
        # (the mean feeds the variance), not a fused one-pass statistic.
        x = args[0]
        dims = node.kwargs.get("dim", args[1] if len(args) > 1 else None)
        correction = node.kwargs.get("correction", 1)
        if dims is None or not node.kwargs.get("keepdim", False) or b.dtypes[x] != torch.float32:
            raise NotImplementedError("var_mean: an fp32 input, explicit dims and keepdim=True only")
        d = b.dims[x]
        count = 1
        for i in _norm_dims(dims, len(d)):
            count *= b.ax.size[d[i]] if d[i] is not None else 1
        mean = _reduce(b, b.fresh(), "mean", x, dims, True, torch.float32)
        centered = b.emit("map", b.fresh(), b.broadcast([(0, x), (1, mean)]), torch.float32, fn="sub", args=[x, mean])
        sq = b.emit("map", b.fresh(), list(b.dims[centered]), torch.float32, fn="mul", args=[centered, centered])
        var = _reduce(b, b.fresh(), "mean", sq, dims, True, torch.float32)
        if correction:
            var = b.emit("map", b.fresh(), list(b.dims[var]), torch.float32, fn="mul",
                         args=[var, count / (count - correction)])
        return (var, mean)
    if t == aten.add_.Scalar and node.args[0].op != "placeholder":
        # In-place on a fresh value (decomposed RMSNorm's ``mean + eps``): functional, the result rebinds it.
        return b.emit("map", name, list(b.dims[args[0]]), b.dtypes[args[0]], fn="add", args=list(args[:2]))
    raise NotImplementedError(f"unsupported ATen op {t}")


def _exchange(b: _Builder, name: str, op: str, args: list[Any], dtype: torch.dtype) -> str:
    """``torch.distributed``'s functional collectives (what Dynamo leaves in a graph)."""
    x, rest = args[0], args[1:]
    d = list(b.dims[x])
    if len(d) != 2 or None in d:
        raise NotImplementedError(f"{op}: [rows, columns] values only")
    if op in ("all_reduce", "reduce_scatter_tensor") and rest[0].lower() != "sum":
        raise NotImplementedError(f"{op}: only sums over the ranks are modeled, got {rest[0]!r}")
    rows = b.ax.size[d[0]]
    if op == "all_reduce":
        from torch.distributed.distributed_c10d import _resolve_process_group

        group = rest[1]
        return b.emit("exchange", name, d, dtype, collective=op, x=x, parts=_resolve_process_group(group).size(),
                      group=group)
    if op == "reduce_scatter_tensor":
        _, parts, group = rest
        if rows % parts:
            raise NotImplementedError(f"{op}: {rows} rows over {parts} ranks")
        return b.emit("exchange", name, [b.ax.new(rows // parts), d[1]], dtype, collective="reduce_scatter", x=x,
                      parts=parts, group=group)
    if op == "all_gather_into_tensor":
        parts, group = rest
        return b.emit("exchange", name, [b.ax.new(rows * parts), d[1]], dtype, collective="all_gather", x=x,
                      parts=parts, group=group)
    raise NotImplementedError(f"unsupported collective {op}")


def _reduce(b: _Builder, name: str, fn: str, x: str, dims: Sequence[int], keepdim: bool, dtype: torch.dtype) -> str:
    d = list(b.dims[x])
    red = _norm_dims(dims, len(d))
    axes = [d[i] for i in red if d[i] is not None]
    out = [None if i in red else a
           for i, a in enumerate(d)] if keepdim else [a for i, a in enumerate(d) if i not in red]
    return b.emit("reduce", name, out, dtype, fn=fn, x=x, axes=axes)


# Composite ATen ops expanded before tracing, with Inductor's own decompositions. The list is selective:
# ``silu``, ``addmm`` and casts stay whole because they are the units the tile transforms and the rounding
# rules work on, and Inductor's table would turn them into exp/div chains and prims.
_DECOMPOSE = (aten.native_layer_norm.default, )


def decompositions() -> dict:
    try:
        from torch._inductor.decomposition import select_decomp_table
        table = select_decomp_table()
    except ImportError:
        from torch._decomp import get_decompositions
        table = get_decompositions(list(_DECOMPOSE))
    return {op: table[op] for op in _DECOMPOSE if op in table}


def _source(b: _Builder, name: str) -> str:
    while name in b.alias_of:
        name = b.alias_of[name]
    return name


def _clash(b: _Builder) -> bool:
    for d in b.dims.values():
        roots = [b.ax.find(a) for a in d if a is not None]
        if len(set(roots)) != len(roots):
            return True
    return False


def _operand(kw: dict, arg: str | int) -> str:
    return kw[arg] if isinstance(arg, str) else kw["args"][arg]


def _set_operand(kw: dict, arg: str | int, name: str) -> None:
    if isinstance(arg, str):
        kw[arg] = name
    else:
        kw["args"][arg] = name


def _producers(b: _Builder) -> dict[str, dict]:
    return {kw["out"]: (kind, kw) for kind, kw in b.raw_ops if kind != "alias"}


def _input_only(b: _Builder, name: str, prods: dict) -> bool:
    """Whether ``name`` is an input, or pointwise maps of inputs only (re-indexable by recomputing over views)."""
    name = _source(b, name)
    if name in b.inputs:
        return True
    kind, kw = prods[name]
    return kind == "map" and all(_input_only(b, a, prods) for a in kw["args"] if isinstance(a, str))


def _reindex(b: _Builder, name: str, subst: dict[int, int], before: dict, prods: dict, memo: dict) -> str:
    """``name`` with every axis whose root is a key of ``subst`` replaced: an input becomes a view over the
    same storage; a pointwise map of inputs is recomputed over the re-indexed operands, before op ``before``."""
    name = _source(b, name)
    if name in memo:
        return memo[name]

    def sub(d: _Dims) -> _Dims:
        return [subst.get(b.ax.find(a), a) if a is not None else None for a in d]

    if name in b.inputs:
        src = b.views.get(name, name)
        out = f"{src}_view{sum(v == src for v in b.views.values())}"
        b.inputs.append(out)
        b.views[out] = src
    else:
        kind, kw = prods[name]
        if kind != "map":
            raise NotImplementedError(f"{name} is read under two axis identities (e.g. x[m, k] * (x @ w)[m, n] with "
                                      "k == n); only inputs and pointwise maps of inputs can be re-indexed")
        out = b.fresh()
        args = [_reindex(b, a, subst, before, prods, memo) if isinstance(a, str) else a for a in kw["args"]]
        at = next(i for i, (_, k) in enumerate(b.raw_ops) if k is before)
        b.raw_ops.insert(at, ("map", dict(kw, out=out, args=args)))
    b.dims[out] = sub(b.dims[name])
    b.dtypes[out] = b.dtypes[name]
    memo[name] = out
    return out


def _unify(b: _Builder) -> None:
    """Apply the alignments in op order: per op, first the operands that depend on a contraction or reduction,
    then input-only ones. Each alignment unifies the op's domain axis with the operand's axis unless some value
    would then hold one axis twice; that operand is then re-indexed (``_reindex``) onto the domain axis.
    Programs without such a conflict get exactly the axes eager unification gave."""
    ops = [kw for _, kw in b.raw_ops]
    prods = _producers(b)
    uses: dict[tuple[int, str | int], list[_Align]] = {}
    for al in b.aligns:
        uses.setdefault((al.op, al.arg), []).append(al)
    order = sorted(uses, key=lambda u: (u[0], _input_only(b, _operand(ops[u[0]], u[1]), prods)))
    for use in order:
        kw = ops[use[0]]
        operand = _operand(kw, use[1])
        rejected = []
        for al in uses[use]:
            snap = b.ax.snapshot()
            b.ax.union(al.axis, b.dims[operand][al.dim])
            if _clash(b):
                b.ax.restore(snap)
                rejected.append(al)
        if not rejected:
            continue
        if not _input_only(b, operand, prods):
            raise NotImplementedError(f"{operand} is read under two axis identities (e.g. x[m, k] * (x @ w)[m, n] "
                                      "with k == n); only inputs and pointwise maps of inputs can be re-indexed")
        subst = {}
        for al in rejected:
            new = b.ax.new(b.ax.size[al.axis])
            subst[b.ax.find(b.dims[operand][al.dim])] = new
            b.ax.union(al.axis, new)
        _set_operand(kw, use[1], _reindex(b, operand, subst, kw, prods, {}))
        prods = _producers(b)
        if _clash(b):
            raise NotImplementedError(f"{operand}: re-indexing does not keep every value's axes distinct")


def _finalize(b: _Builder) -> Program:
    _unify(b)
    roots = sorted({b.ax.find(i) for i in range(len(b.ax.parent))})
    names = {r: f"a{i}" for i, r in enumerate(roots)}

    def axname(a: int) -> str:
        return names[b.ax.find(a)]

    alias: dict[str, str] = {}

    def resolve(v: str | Scalar) -> str | Scalar:
        while isinstance(v, str) and v in alias:
            v = alias[v]
        return v

    values: dict[str, Value] = {}

    def value(name: str) -> None:
        values[name] = Value(name, tuple(axname(a) for a in b.dims[name] if a is not None), b.dtypes[name])

    for name in b.inputs:
        value(name)
    for name in b.dims:
        axes = [b.ax.find(a) for a in b.dims[name] if a is not None]
        if len(set(axes)) != len(axes):
            raise AssertionError(f"{name}: two dims of one value unified to the same axis")
    ops: list[Op] = []
    for kind, kw in b.raw_ops:
        if kind == "alias":
            alias[kw["out"]] = kw["x"]
            continue
        value(kw["out"])
        if kind == "contract":
            scales = tuple(resolve(x) for x in kw["scales"]) if "scales" in kw else None
            ops.append(
                Contract(kw["out"], resolve(kw["lhs"]), resolve(kw["rhs"]), tuple(axname(a) for a in kw["reduce"]),
                         scales, kw.get("format", "")))
        elif kind == "map":
            dtype = values[kw["out"]].dtype if kw["fn"] == "cast" else None
            ops.append(Map(kw["out"], kw["fn"], tuple(resolve(a) for a in kw["args"]), dtype))
        elif kind == "exchange":
            ops.append(Exchange(kw["out"], kw["collective"], resolve(kw["x"]), kw["parts"], kw["group"]))
        else:
            ops.append(Reduce(kw["out"], kw["fn"], resolve(kw["x"]), tuple(axname(a) for a in kw["axes"])))
    outputs = [resolve(o) for o in b.outputs]
    if len(set(outputs)) != len(outputs):
        raise NotImplementedError("one value returned twice")

    def dim_index(fx_name: str, value_name: str) -> tuple[int, ...]:
        pos = {axname(a): i for i, a in enumerate(b.dims[fx_name]) if a is not None}
        return tuple(pos[a] for a in values[value_name].axes)

    tensor_dims = {n: dim_index(n, n) for n in b.inputs}
    output_shapes = {}
    for raw, o in zip(b.outputs, outputs):
        if o in b.inputs:
            raise NotImplementedError("an output aliases an input")
        tensor_dims[o] = dim_index(raw, o)
        output_shapes[o] = tuple(1 if a is None else b.ax.size[b.ax.find(a)] for a in b.dims[raw])
    axes = {names[r]: b.ax.size[r] for r in roots}
    layouts = {n: values[n].axes for n in b.inputs}
    input_shapes = {n: tuple(1 if a is None else b.ax.size[b.ax.find(a)] for a in b.dims[n]) for n in b.inputs}
    prog = Program(axes=axes, values=values, inputs=list(b.inputs), outputs=outputs, ops=ops, input_layouts=layouts,
                   tensor_dims=tensor_dims, output_shapes=output_shapes, input_shapes=input_shapes, views=dict(b.views))
    prog.prune()
    used = {a for v in prog.values.values() for a in v.axes}
    prog.axes = {a: s for a, s in prog.axes.items() if a in used}
    return prog


def _meta(t: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta")


def from_graph(gm: torch.fx.GraphModule, input_names: Sequence[str] | None = None) -> Program:
    """Build a Program from an ATen-level FX graph with fake-tensor metadata."""
    table = decompositions()
    if any(n.target in table for n in gm.graph.nodes):
        from torch.fx.experimental.proxy_tensor import make_fx

        metas = [_meta(n.meta["val"]) for n in gm.graph.nodes if n.op == "placeholder"]
        gm = make_fx(gm, decomposition_table=table)(*metas)
    b = _Builder()
    env: dict[torch.fx.Node, str | Scalar] = {}
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    names = list(input_names) if input_names is not None else [n.name for n in placeholders]
    for node, name in zip(placeholders, names):
        b.add_input(name, node.meta["val"])
        env[node] = name
    for node in gm.graph.nodes:
        if node.op == "call_function":
            env[node] = _handle(b, node, env)
        elif node.op == "output":
            outs = node.args[0]
            outs = outs if isinstance(outs, (list, tuple)) else [outs]
            b.outputs = [env[o] for o in outs]
    return _finalize(b)


def trace(fn: Callable[..., Any], example_inputs: Sequence[torch.Tensor],
          input_names: Sequence[str] | None = None) -> Program:
    """Trace ``fn`` to ATen with ``make_fx`` on meta tensors and normalize it."""
    from torch.fx.experimental.proxy_tensor import make_fx

    metas = [_meta(t) for t in example_inputs]
    gm = make_fx(fn, decomposition_table=decompositions())(*metas)
    if input_names is None:
        import inspect

        input_names = list(inspect.signature(fn).parameters)[:len(example_inputs)]
    return from_graph(gm, input_names)


_EVAL_UNARY = {
    "rsqrt": torch.rsqrt, "sqrt": torch.sqrt, "sigmoid": torch.sigmoid, "relu": torch.relu, "neg": torch.neg, "exp":
    torch.exp, "erf": torch.erf, "tanh": torch.tanh, "silu": torch.nn.functional.silu,
    # Approximate realizations evaluate as the exact function they bound.
    "sigmoid_approx": torch.sigmoid, "silu_approx": torch.nn.functional.silu, "gelu_fast":
    lambda x: torch.nn.functional.gelu(x.float()), "gelu_grad_fast":
    lambda x: torch.special.ndtr(x.float()) + x.float() * torch.exp(-0.5 * x.float()**2) * 0.3989422804014327,
    "silu_fast": lambda x: torch.nn.functional.silu(x.float()), "sigmoid_fast": lambda x: torch.sigmoid(x.float())
}
_EVAL_BINARY = {
    "add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div, "max":
    lambda a, b: torch.maximum(a, torch.as_tensor(b, dtype=a.dtype, device=a.device))
}


def to_axes(prog: Program, name: str, t: torch.Tensor) -> torch.Tensor:
    """A leaf tensor (ATen shape) as its value's axes, in value-axis order."""
    dims = prog.tensor_dims[name]
    return t.squeeze().permute([sorted(dims).index(d) for d in dims])


def from_axes(prog: Program, name: str, t: torch.Tensor) -> torch.Tensor:
    """An output value (value-axis order) in its ATen shape."""
    dims = prog.tensor_dims[name]
    return t.permute([dims.index(d) for d in sorted(dims)]).reshape(prog.output_shapes[name])


def mx_unblock_scales(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """The E8M0 scales of a [rows, k] operand as a [rows, k // 32] tensor, from the blocked layout: 512-byte
    atoms of 128 rows x 4 scales, atoms row-major over (row blocks, scale-column blocks); within an atom, row
    ``32 * i + j`` and scale column ``c`` sit at byte ``16 * j + 4 * i + c``."""
    kc = k // MX_BLOCK
    rp, kp = _round_up(rows, 128), _round_up(kc, 4)
    u = scale.reshape(-1).view(torch.uint8).reshape(rp // 128, kp // 4, 32, 4, 4)
    return u.permute(0, 3, 2, 1, 4).reshape(rp, kp)[:rows, :kc].contiguous().view(torch.float8_e8m0fnu)


def mx_decode(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """fp32 values of [rows, k] block-scaled data: each element times its block's scale (E8M0 255 is NaN)."""
    rows, k = data.shape
    s = mx_unblock_scales(scale, rows, k).float()
    return data.float() * s.repeat_interleave(MX_BLOCK, dim=1)


def _decode_operand(prog: Program, v: str, k: str, data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    axes = prog.values[v].axes
    perm = [1 - axes.index(k), axes.index(k)]
    return mx_decode(data.permute(*perm), scale).permute(*perm)


def run_ops(prog: Program, ops: Sequence[Op], env: dict[str, torch.Tensor]) -> None:
    """Run ``ops`` with torch ops over value-axis-order tensors in ``env`` (contractions accumulate in fp32)."""
    letters = {a: chr(ord("a") + i) for i, a in enumerate(prog.axes)}

    def bcast(v: str, axes: tuple[str, ...]) -> torch.Tensor:
        own = prog.values[v].axes
        t = env[v].permute([own.index(a) for a in axes if a in own])
        shape = [prog.axes[a] if a in own else 1 for a in axes]
        return t.reshape(shape)

    for op in ops:
        out_axes = prog.values[op.out].axes
        if isinstance(op, Contract):
            la, ra = prog.values[op.lhs].axes, prog.values[op.rhs].axes
            spec = f"{''.join(letters[a] for a in la)},{''.join(letters[a] for a in ra)}->" \
                   f"{''.join(letters[a] for a in out_axes)}"
            lhs, rhs = env[op.lhs].float(), env[op.rhs].float()
            if op.scales:
                k = op.reduce_axes[0]
                lhs = _decode_operand(prog, op.lhs, k, env[op.lhs], env[op.scales[0]])
                rhs = _decode_operand(prog, op.rhs, k, env[op.rhs], env[op.scales[1]])
            r = torch.einsum(spec, lhs, rhs)
            for a, b, _ in op.terms:
                spec = "{},{}->{}".format(*("".join(letters[x] for x in prog.values[v].axes) for v in (a, b, op.out)))
                r = r + torch.einsum(spec, env[a].float(), env[b].float())
            env[op.out] = r.to(prog.values[op.out].dtype)
        elif isinstance(op, Map):
            args = [bcast(a, out_axes) if isinstance(a, str) else a for a in op.args]
            if op.fn == "cast":
                r = args[0].to(op.dtype)
            elif op.fn in _EVAL_BINARY:
                r = _EVAL_BINARY[op.fn](*args)
            else:
                r = _EVAL_UNARY[op.fn](args[0])
            env[op.out] = r.expand([prog.axes[a] for a in out_axes]).to(prog.values[op.out].dtype).contiguous()
        elif isinstance(op, Exchange):
            c10d, x = torch.ops._c10d_functional, env[op.x].contiguous()
            if op.kind == "all_reduce":
                r = c10d.all_reduce(x.float(), "sum", op.group)
            elif op.kind == "reduce_scatter":
                r = c10d.reduce_scatter_tensor(x.float(), "sum", op.parts, op.group)
            else:
                r = c10d.all_gather_into_tensor(x, op.parts, op.group)
            env[op.out] = c10d.wait_tensor(r).to(prog.values[op.out].dtype)
        else:
            x = env[op.x]
            xa = prog.values[op.x].axes
            dims = [xa.index(a) for a in op.axes]
            r = x.sum(dims) if op.fn == "sum" else x.mean(dims)
            env[op.out] = r.to(prog.values[op.out].dtype)


def leaf_values(prog: Program, inputs: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
    """The Program's inputs and views as tensors in value-axis order."""
    given, env = dict(zip(prog.signature, inputs)), {}
    for name in prog.inputs:
        t = given[prog.views.get(name, name)]
        env[name] = to_axes(prog, name, t[slice(*prog.row_ranges[name])] if name in prog.row_ranges else t)
    return env


def evaluate(prog: Program, inputs: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Reference interpreter: run the Program with torch ops, contractions accumulated in fp32.

    Tensors are kept in value-axis order; outputs are returned in their ATen shapes. This is the
    semantic oracle for CPU tests of tracing and rewrites, independent of any lowering.
    """
    env = leaf_values(prog, inputs)
    run_ops(prog, prog.ops, env)
    return [from_axes(prog, o, env[o]) for o in prog.outputs]
