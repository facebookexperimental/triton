"""Row units realized by Inductor: TorchTLX Next keeps the decision, Inductor generates the kernel.

A row unit is what no composed kernel absorbs: deferred epilogues (a split-K combine and LayerNorm after
it), prologue norms, maps over several contractions. Inductor's pointwise and reduction fusion covers these
well; TorchTLX Next still decides where the unit's boundaries are, which values its producers leave in HBM
(including partial workspaces) and whether to use this realization at all (measured like any other option).

The unit becomes a torch function over the Program's own op semantics (``semantic.run_ops``); Inductor
compiles it (``torch.compile``) on first call. Its numerics are Inductor's for those ops: reductions and the
partial combine run in an order Inductor chooses (an accumulation-order difference), checked against the
oracle when the plan is validated (searched plans; not explicit strategies or ``autotune=False``).

The partials honor the ``Partial`` contract exactly as the generated kernels do (``Partial.reference_combine``:
fp32 blocks, fixed sum, post-combine scale); a contract this realization cannot honor is rejected by
``Partial``/``check_value`` before it gets here. The compiled-unit cache is keyed by the unit's complete
semantic identity (``unit_key``); runtime guards and specialization are Inductor's.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Callable, Sequence

import torch

from .partition import Partial
from .semantic import Map, Program, Reduce, from_axes, run_ops, to_axes

_COMPILED: dict[str, Callable] = {}


def row_function(prog: Program, ops: Sequence[Map | Reduce], stored: Sequence[str], leaves: Sequence[str],
                 partials: dict[str, Partial]) -> Callable:
    """``fn(*workspaces, *leaves) -> stored values``: combine the partials, then run ``ops``.

    Program inputs arrive in their ATen layout; scratch values (written by earlier kernels) in value-axis order;
    graph outputs are returned in their ATen shape, other stored values in value-axis order.
    """
    order = list(partials)

    def fn(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        env: dict[str, torch.Tensor] = {}
        for v, ws in zip(order, args):
            env[v] = partials[v].reference_combine(ws)
        for v, t in zip(leaves, args[len(order):]):
            env[v] = to_axes(prog, v, t) if v in prog.inputs else t
        run_ops(prog, ops, env)
        return tuple(from_axes(prog, v, env[v]) if v in prog.outputs else env[v].contiguous() for v in stored)

    return fn


def unit_key(prog: Program, ops: Sequence[Map | Reduce], outs: Sequence[str], leaves: Sequence[str],
             partials: dict[str, Partial]) -> str:
    """The unit's complete semantic identity: its ops and their operands, every value's axes, extents and dtype,
    operand indexing (input views and the storage they read), leaf and output layouts, and the partial contracts
    (without kernel-local workspace names); the torch version and device capability are added as context."""
    values = sorted({op.out for op in ops} | set(leaves) | set(partials))
    axes = sorted({a for v in values for a in prog.values[v].axes})
    ident = {
        "ops": [repr(op) for op in ops],
        "values": [(v, prog.values[v].axes, str(prog.values[v].dtype)) for v in values],
        "axes": [(a, prog.axes[a]) for a in axes],
        "leaves": [(v, v in prog.inputs, prog.views.get(v), prog.input_layouts.get(v), prog.tensor_dims.get(v),
                    prog.input_shapes.get(v)) for v in leaves],
        "outputs": [(v, v in prog.outputs, prog.tensor_dims.get(v), prog.output_shapes.get(v)) for v in outs],
        "partials": [(v, repr(dataclasses.replace(p, workspace=""))) for v, p in partials.items()],
        "context": (torch.__version__, torch.cuda.get_device_capability() if torch.cuda.is_available() else None),
    }
    return repr(ident)


def unit_text(name: str, prog: Program, ops: Sequence[Map | Reduce], outs: Sequence[str], leaves: Sequence[str],
              partials: dict[str, Partial], key: str) -> str:
    """What a dump records about an external unit: enough to rebuild it (``row_function`` over these ops) or to
    reproduce it standalone (the FX graph Inductor compiles). Inductor's own generated code is not included;
    ``TORCH_LOGS=output_code`` prints it at first call."""
    from torch.fx.experimental.proxy_tensor import make_fx

    lines = [
        f"external unit {name}: realized by Inductor at first call; not TorchTLX Next generated source",
        f"key sha256 {hashlib.sha256(key.encode()).hexdigest()}"
    ]
    for v, p in partials.items():
        lines.append(f"partial {v}: {p.parts} x {p.extents} {p.dtype}, combine {p.combine}" +
                     (f", then / {p.scale}" if p.scale else "") + f" ({p.numerics})")
    for v in leaves:
        where = (f"input view of {prog.views[v]}" if v in prog.views else "input") if v in prog.inputs else "scratch"
        lines.append(f"leaf {v}[{', '.join(prog.values[v].axes)}] {prog.values[v].dtype} ({where}, tensor dims "
                     f"{prog.tensor_dims.get(v)}, shape {prog.input_shapes.get(v)})")
    for op in ops:
        lines.append(f"op {op.out}[{', '.join(prog.values[op.out].axes)}] {prog.values[op.out].dtype} = {op}")
    lines.append(f"outputs {list(outs)}")
    metas = [torch.empty(p.parts * math.prod(p.extents), dtype=torch.float32, device="meta") for p in partials.values()]
    for v in leaves:
        shape = prog.input_shapes[v] if v in prog.inputs else tuple(prog.axes[a] for a in prog.values[v].axes)
        metas.append(torch.empty(shape, dtype=prog.values[v].dtype, device="meta"))
    gm = make_fx(row_function(prog, ops, outs, leaves, partials))(*metas)
    lines.append("fx graph (arguments: partial workspaces, then leaves in the order above):")
    lines.append(gm.code.strip())
    return "\n".join(lines)


def compiled(key: str, make: Callable[[], Callable]) -> Callable:
    """One ``torch.compile`` per distinct unit (by its description) per process."""
    digest = hashlib.sha256(key.encode()).hexdigest()
    if digest not in _COMPILED:
        _COMPILED[digest] = torch.compile(make(), fullgraph=True, dynamic=False)
    return _COMPILED[digest]
