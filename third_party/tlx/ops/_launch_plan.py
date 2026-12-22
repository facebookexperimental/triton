"""Launch plans: what a launcher would launch, without launching it.

A gfx1250 launcher that takes an explicit target (``hw.target.explicit_target``)
returns one of these instead of launching, so a compile-only caller can compile
each launch for a part it named rather than for a device it can see. The live
launcher runs the same plan function with ``target=None``, which performs the
device queries it always performed, and then executes the launches itself --
the plan is the shared code, not a parallel description of it that could drift.

Buffers are identified by tensor identity. ``Launch.buffers`` names the direct
tensor arguments of that launch, with their role in that launch, so a buffer
one launch writes and the next reads appears in both. ``PointerTable``
identifies an argument that holds raw addresses, together with the buffers
those addresses point at, in order: the addresses themselves are only ever
meaningful in this process, so a caller recording a plan must record the
buffers and rebuild the table, never copy the table's contents.
``LaunchPlan.buffers`` is the plan-level union -- inputs, intermediates,
metadata and outputs, including matrices that aren't kernel arguments at all
and including everything an empty plan allocated.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

from ._catalog import InvalidInput


class PlanBuffer(NamedTuple):
    """One named tensor and its role: "in", "out", "inout" or "intermediate"."""

    name: str
    tensor: Any
    role: str


class PointerTable(NamedTuple):
    """``Launch.args[arg_index]`` holds addresses of ``buffers``, in order."""

    arg_index: int
    buffers: tuple[PlanBuffer, ...]


class Launch(NamedTuple):
    """One kernel launch, exactly as the live path issues it.

    ``grid`` is a concrete tuple for an explicit target. Live, an autotuned
    launch keeps the autotuner object and its ``lambda meta:`` grid, which is
    why an explicit target refuses an autotuning space instead.
    """

    kernel: Any
    grid: Any
    args: tuple
    kwargs: dict
    buffers: tuple[PlanBuffer, ...] = ()
    pointer_tables: tuple[PointerTable, ...] = ()


class LaunchPlan(NamedTuple):
    """Every launch of one call, in order, plus what the call returns.

    ``launches`` is empty when the live call launches nothing (an empty group,
    no tiles). ``outputs`` is a tensor or a list of them, matching the live
    return value.
    """

    launches: tuple[Launch, ...]
    outputs: Any
    buffers: tuple[PlanBuffer, ...] = ()


def _buffers(*named: tuple[str, Any, str]) -> tuple[PlanBuffer, ...]:
    return tuple(PlanBuffer(name, tensor, role) for name, tensor, role in named)


def _matrix_buffers(prefix: str, tensors, role: str) -> tuple[PlanBuffer, ...]:
    return tuple(PlanBuffer(f"{prefix}{index}", tensor, role) for index, tensor in enumerate(tensors))


def _check_explicit_target(target, tensors, *, arch: Optional[str] = None) -> None:
    """Refuse anything a plan can't honestly claim. A no-op for the live path.

    An explicit target means the caller named the part, so the tensors must be
    on the CPU: a device tensor paired with a named target that may not be
    that device is a claim nobody can check, and a compile-only caller has no
    reason to want one. ``None`` entries in ``tensors`` are skipped, for
    optional outputs.
    """
    if target is None:
        return
    if not getattr(target, "explicit", False):
        raise InvalidInput("a launch plan needs a target from explicit_target(), not a resolved device")
    if arch is not None and target.key != arch:
        raise InvalidInput(f"this implementation is {arch}; got an explicit {target.key} target")
    for tensor in tensors:
        if tensor is not None and tensor.device.type != "cpu":
            raise InvalidInput("an explicit target requires CPU tensors; "
                               f"got a {tensor.device} tensor")


def _execute(plan: LaunchPlan) -> None:
    """Issue every launch in order. Device contexts stay with the launcher."""
    for launch in plan.launches:
        launch.kernel[launch.grid](*launch.args, **launch.kwargs)
