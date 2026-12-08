"""TLX helpers shared by the kernels: layouts given by explicit bases (:class:`linear_layout`, :func:`glayout`),
the one-element-per-thread lane layout, a CTA barrier, operand-less asm and one-buffer LDS allocations.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.core import _aggregate as aggregate  # noqa: F401  (re-exported)


class linear_layout(tlx.layout_encoding):
    """A distributed linear layout given by explicit register / lane / warp bases. ``tlx.layout`` only takes a CuTe shape/stride, which cannot express a basis that
    maps a register or lane to the same coordinate as another (a broadcast) in every rank; the builder's
    ``make_linear_encoding_attr`` can."""

    def __init__(self, reg_bases, lane_bases, warp_bases, shape):
        super().__init__()
        self.reg_bases = [list(map(int, b)) for b in reg_bases]
        self.lane_bases = [list(map(int, b)) for b in lane_bases]
        self.warp_bases = [list(map(int, b)) for b in warp_bases]
        self.shape = list(map(int, shape))

    def to_ir(self, builder, shape=None, element_type=None):
        del shape, element_type
        return builder.make_linear_encoding_attr(self.reg_bases, self.lane_bases, self.warp_bases, self.shape)

    def __repr__(self):
        return f"linear_layout(reg={self.reg_bases}, lane={self.lane_bases}, warp={self.warp_bases}, shape={self.shape})"

    def __eq__(self, other):
        return isinstance(other, linear_layout) and vars(self) == vars(other)

    def __hash__(self):
        return hash(repr(self))


class _GluonBuilder:
    """A host-side Gluon op builder (no module, no kernel): only its layout conversion is used. A class, so that the
    JIT's dependency scan of :func:`glayout` accepts the reference."""
    _state = []

    @classmethod
    def get(cls):
        if not cls._state:
            from triton._C.libtriton import gluon_ir, ir
            ctx = ir.context()
            ir.load_dialects(ctx)
            cls._state.extend((ctx, gluon_ir.GluonOpBuilder(ctx)))
            import atexit
            atexit.register(cls._state.clear)  # release the bindings before interpreter shutdown
        return cls._state[1]


@triton.constexpr_function
def glayout(layout, shape):
    """The distributed Gluon layout ``layout`` (a ``triton.experimental.gluon.language`` layout object: blocked,
    slice, ...) of a tensor of ``shape``, as a TLX :class:`linear_layout` with the same bases.

    The bases come from the compiler's own ``toLinearLayout`` (``GluonOpBuilder.to_linear_layout``, the binding behind
    ``gl.to_linear_layout``), run on the host, so they are exact by construction (TLX has no blocked
    layout and no ``to_linear_layout``). A linear layout is bound to its shape: pin each shape with its own
    ``glayout``."""
    b = getattr(_GluonBuilder, "get")()  # by name: the JIT dependency scan rejects a plain method reference
    ll = b.to_linear_layout(layout._to_ir(b), [int(d) for d in shape])
    return linear_layout(ll.reg_bases, ll.lane_bases, ll.warp_bases, [int(d) for d in shape])


@triton.constexpr_function
def regs_per_thread(layout):
    """Registers a thread holds of a tensor in ``layout`` (a :class:`linear_layout`, or a ``tlx.slice_layout`` of
    one): ``2 ** (register bases)``; a slice drops the bases that vanish with its dimension, as the compiler's slice
    of a linear layout does. ``tl.inline_asm_elementwise(pack=P)`` emits ``registers / P`` asm instances, so an asm
    meant to cover a thread's whole share in one instance (one poll round trip) packs this many."""
    if isinstance(layout, linear_layout):
        return 2**len(layout.reg_bases)
    parent, dim = layout.parent, layout.dim
    assert isinstance(parent, linear_layout), f"regs_per_thread: {layout!r} is not a linear layout or a slice of one"
    kept = [b for b in parent.reg_bases if any(x != 0 for i, x in enumerate(b) if i != dim)]
    return 2**len(kept)


@triton.constexpr_function
def lane_layout(num_warps):
    """One-element-per-thread 1-D layout: thread ``i`` holds element ``i`` (``BlockedLayout([1], [64],
    [num_warps], [0])``)."""
    return tlx.layout(shape=((64 * num_warps, ), ()), stride=((1, ), ()))


@triton.constexpr_function
def next_pow2(n):
    """``triton.next_power_of_2`` as this package's own constexpr function. SGLang replaces
    ``triton.next_power_of_2`` with a plain function at import (``sglang/_platform_stubs.py``), and Triton's cache
    key refuses a plain function referenced from a jit function ("Unsupported function referenced")."""
    n = int(n)
    return 1 << (n - 1).bit_length() if n > 0 else 0


@triton.jit
def lanes():
    """``arange(0, 64 * num_warps)`` in :func:`lane_layout`."""
    return tlx.require_layout(tl.arange(0, 64 * tlx.num_warps()), lane_layout(tlx.num_warps()))


@triton.jit
def barrier():
    """A CTA barrier."""
    tl.debug_barrier()


@triton.jit
def asm_void(ASM: tl.constexpr):
    """A side-effecting asm statement with no operands: TLX's inline asm needs an output, so the statement writes a
    dummy SGPR."""
    tl.inline_asm_elementwise(ASM + "\ns_mov_b32 $0, 0", "=s", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def shared(shape: tl.constexpr, dtype: tl.constexpr, layout: tl.constexpr):
    """One LDS buffer of ``shape`` and ``dtype`` in shared layout ``layout``."""
    return tlx.local_view(tlx.local_alloc(shape, dtype, 1, layout=layout), 0)
