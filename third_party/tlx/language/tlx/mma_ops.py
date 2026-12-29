import triton.language.core as tl

from . import types as tlx
from .utility import cuda_parse_arch


@tl.builtin
def dot(lhs, rhs, acc=None, *, valid_n: tl.constexpr, _semantic=None):
    """Synchronous Hopper dot with a narrower hardware output width.

    The operands and accumulator retain their logical shapes. Columns at or
    above `valid_n` are zero in the FP32 result.
    """
    options = _semantic.builder.options
    assert options.backend_name == "cuda" and cuda_parse_arch(options.arch) == 90, "tlx.dot requires SM90"
    assert len(lhs.shape) == 2 and len(rhs.shape) == 2, "tlx.dot requires rank-2 operands"
    m, k = (tl._unwrap_if_constexpr(dim) for dim in lhs.shape)
    n = tl._unwrap_if_constexpr(rhs.shape[1])
    width = tl._unwrap_if_constexpr(valid_n)
    assert type(width) is int and 0 < width < n and width % 8 == 0, (
        "valid_n must be a positive constexpr multiple of 8 smaller than logical N")
    assert lhs.dtype == rhs.dtype and lhs.dtype in (tl.float16,
                                                    tl.bfloat16), ("tlx.dot requires matching FP16 or BF16 operands")
    assert m % 64 == 0 and k % 16 == 0 and options.num_ctas == 1, (
        "tlx.dot requires M divisible by 64, K divisible by 16 and a single logical CTA")
    value = tl.dot(lhs, rhs, acc, out_dtype=tl.float32, _semantic=_semantic)
    value.handle.set_attr("tlx.wgmma_valid_n", _semantic.builder.get_int32_attr(width))
    return value


@tl.builtin
def amd_packed_dot2(lhs, rhs, acc, input_dtype: tl.constexpr, _semantic=None):
    """Compute one FP32 dot product from each pair of packed FP16 or BF16 inputs.

    Every ``uint32`` element of ``lhs`` and ``rhs`` contains two values
    of ``input_dtype``, which must be ``tl.float16`` or ``tl.bfloat16``.
    The result is ``lhs[0] * rhs[0] + lhs[1] * rhs[1] + acc`` in FP32.
    Inputs, accumulator, and result have the same tensor shape and layout.

    This emits the matching LLVM AMDGPU fdot2 intrinsic rather than inline
    assembly, so the backend retains the DOT dependency and hazard semantics.
    """
    if _semantic.builder.options.backend_name != "hip":
        raise NotImplementedError("tlx.amd_packed_dot2 is only supported on AMD (HIP) backends")
    arch = _semantic.builder.options.arch.split(":", 1)[0]
    assert arch == "gfx950", f"tlx.amd_packed_dot2 currently requires gfx950, got arch={arch}"
    input_dtype = tl._unwrap_if_constexpr(input_dtype)
    assert input_dtype in (tl.float16, tl.bfloat16), f"input_dtype must be tl.float16 or tl.bfloat16, got {input_dtype}"
    for name, value in (("lhs", lhs), ("rhs", rhs), ("acc", acc)):
        assert isinstance(value, tl.tensor) and value.type.is_block(), f"{name} must be a distributed tensor"
    assert lhs.dtype == tl.uint32 and rhs.dtype == tl.uint32, "lhs and rhs must contain packed input pairs as uint32"
    assert acc.dtype == tl.float32, "acc must be an FP32 tensor"
    assert lhs.shape == rhs.shape == acc.shape, "lhs, rhs, and acc must have the same shape"
    handle = _semantic.builder.create_amd_packed_dot2(lhs.handle, rhs.handle, acc.handle,
                                                      input_dtype.to_ir(_semantic.builder))
    return tl.tensor(handle, tl.block_type(tl.float32, lhs.shape))


@tl.builtin
def amd_concat(sources, shape, _semantic=None):
    """Concatenate register fragments without cross-thread movement."""
    sources = tuple(sources)
    assert sources, "sources must not be empty"
    assert all(isinstance(source, tl.tensor) for source in sources), "every source must be a tensor"
    shape = [tl._unwrap_if_constexpr(dim) for dim in shape]
    source_shape = [tl._unwrap_if_constexpr(dim) for dim in sources[0].shape]
    assert len(shape) == len(source_shape), f"shape must have rank {len(source_shape)}, got {len(shape)}"
    assert all(isinstance(dim, int) and dim > 0 for dim in shape), "shape must contain positive constexpr integers"
    assert all(
        list(source.shape) == list(sources[0].shape) and source.dtype == sources[0].dtype
        for source in sources[1:]), "sources must have identical shapes and dtypes"
    source_elements = 1
    result_elements = 1
    for source_dim, result_dim in zip(source_shape, shape):
        assert result_dim % source_dim == 0, "every result dimension must be a multiple of the source dimension"
        source_elements *= source_dim
        result_elements *= result_dim
    assert result_elements == len(sources) * source_elements, "result shape must contain every source exactly once"
    handle = _semantic.builder.create_amd_concat([source.handle for source in sources], shape)
    return tl.tensor(handle, tl.block_type(sources[0].dtype, shape))


@tl.builtin
def extract_slice(source, shape, offsets, _semantic=None):
    """Extract an aligned register slice without cross-thread movement.

    The result preserves ``source``'s distributed layout and selects the
    statically shaped region beginning at ``offsets``. The source and result
    must have identical lane/warp ownership at CTA-tile granularity;
    unsupported or misaligned slices fail during compilation.
    """
    assert isinstance(source, tl.tensor), f"source must be a tensor, got {type(source).__name__}"
    shape = [tl._unwrap_if_constexpr(dim) for dim in shape]
    offsets = [tl._unwrap_if_constexpr(offset) for offset in offsets]
    rank = len(source.shape)
    assert len(shape) == rank, f"shape must have rank {rank}, got {len(shape)}"
    assert len(offsets) == rank, f"offsets must have rank {rank}, got {len(offsets)}"
    assert all(isinstance(dim, int) and dim > 0 for dim in shape), "shape must contain positive constexpr integers"
    assert all(isinstance(offset, int) and offset >= 0
               for offset in offsets), ("offsets must contain non-negative constexpr integers")
    for axis, (extent, offset, source_extent) in enumerate(zip(shape, offsets, source.shape)):
        source_extent = tl._unwrap_if_constexpr(source_extent)
        assert offset + extent <= source_extent, (
            f"slice exceeds source extent at axis {axis}: {offset} + {extent} > {source_extent}")
    handle = _semantic.builder.create_amd_extract_slice(source.handle, shape, offsets)
    return tl.tensor(handle, tl.block_type(source.dtype, shape))


@tl.builtin
def rematerialized_range(
    start,
    end,
    identity,
    placement=None,
    _semantic=None,
):
    """Materialize a distributed integer range at this source location.

    This has the same numerical values as ``tl.arange(start, end)``. Unlike a
    pure range, instances with distinct ``identity`` values are kept separate
    under common-subexpression elimination, so cheap lane/warp coordinate
    arithmetic can be recomputed near each use instead of remaining live
    through a register-intensive software pipeline. ``placement`` supplies an
    optional scheduling dependency that keeps the range near that source
    location.
    """
    start = tl._unwrap_if_constexpr(start)
    end = tl._unwrap_if_constexpr(end)
    identity = tl._unwrap_if_constexpr(identity)
    assert isinstance(start, int) and not isinstance(start, bool), ("start must be a constexpr integer")
    assert isinstance(
        end, int) and not isinstance(end, bool) and end > start, ("end must be a constexpr integer greater than start")
    assert isinstance(identity, int) and not isinstance(identity, bool), ("identity must be a constexpr integer")
    placement = tl._unwrap_if_constexpr(placement)
    if placement is None:
        placement = 0
    placement = _semantic.to_tensor(placement)
    placement = _semantic.cast(placement, tl.int32)
    assert not placement.type.is_block(), "placement must be a scalar"

    shape = [end - start]
    handle = _semantic.builder.create_amd_rematerialized_range(
        start,
        end,
        identity,
        placement.handle,
    )
    return tl.tensor(handle, tl.block_type(tl.int32, shape))


@tl.builtin
def amd_register_resident(
    value,
    register_class: tl.constexpr = "agpr",
    registers_per_group: tl.constexpr = 1,
    _semantic=None,
):
    """Constrain a distributed tensor's native register groups at one point.

    Returns ``value`` unchanged while making all of its packed per-thread
    groups visible to the allocator together. ``register_class`` is ``"agpr"``
    or ``"vgpr"``. ``registers_per_group`` is the power-of-two number of
    consecutive 32-bit registers in each group, from 1 through 32; separate
    groups need not be adjacent.

    This does not select physical register numbers, prevent spills, reserve the
    registers for the value's entire lifetime, or guarantee an occupancy level.
    """
    register_class = tl._unwrap_if_constexpr(register_class)
    registers_per_group = tl._unwrap_if_constexpr(registers_per_group)
    assert isinstance(value, tl.tensor) and value.type.is_block(), "value must be a distributed tensor"
    assert value.dtype.is_int() or value.dtype.is_floating(), "value elements must be integer or floating-point"
    assert value.dtype.primitive_bitwidth in (16, 32), "value elements must be 16 or 32 bits"
    assert register_class in ("agpr", "vgpr"), ('register_class must be either "agpr" or "vgpr"')
    assert (isinstance(registers_per_group, int) and not isinstance(registers_per_group, bool) and registers_per_group
            in (1, 2, 4, 8, 16, 32)), "registers_per_group must be a power of two between 1 and 32"
    handle = _semantic.builder.create_amd_register_resident(value.handle, register_class, registers_per_group)
    return tl.tensor(handle, value.type)


@tl.builtin
def amd_register_class_anchor(
    value,
    register_class: tl.constexpr = "vgpr",
    _semantic=None,
):
    """Anchor each native AMD value in a requested register class.

    Returns ``value`` unchanged. Each packed 32-bit register value crosses an
    independent, side-effecting tied ``"agpr"`` or ``"vgpr"`` constraint, so
    the operation is an allocator and scheduling anchor without a whole-tensor
    residency requirement.

    LLVM may coalesce a tied input and output. This operation therefore does
    not guarantee a new physical live interval, a copy, a shorter live range,
    spill avoidance, or a particular occupancy. Use
    :func:`amd_register_resident` when all groups must be allocatable at one
    common point, and always consume the value returned by this operation.
    """
    register_class = tl._unwrap_if_constexpr(register_class)
    assert isinstance(value, tl.tensor) and value.type.is_block(), "value must be a distributed tensor"
    assert value.dtype.is_int() or value.dtype.is_floating(), "value elements must be integer or floating-point"
    assert value.dtype.primitive_bitwidth in (16, 32), "value elements must be 16 or 32 bits"
    assert register_class in ("agpr", "vgpr"), ('register_class must be either "agpr" or "vgpr"')
    handle = _semantic.builder.create_amd_register_class_anchor(value.handle, register_class)
    return tl.tensor(handle, value.type)


@tl.builtin
def amd_dot(
    a,
    b,
    acc,
    register_class: tl.constexpr = None,
    mfma_order: tl.constexpr = "auto",
    accumulator_role: tl.constexpr = "transient",
    resident_operand: tl.constexpr = None,
    initialize: tl.constexpr = False,
    _semantic=None,
):
    """The AMD dot: ``acc + a @ b`` with register placement, MFMA order and
    accumulator lifetime as separate options.

    ``register_class`` (``None``, ``"agpr"`` or ``"vgpr"``) is the register
    file requested for the MFMA accumulator input (C) and result (D);
    ``None`` leaves the choice to LLVM. ``mfma_order`` selects how the product
    is lowered. ``accumulator_role`` (``"transient"``, the default, or
    ``"persistent"``) is the accumulator's lifetime contract: phase-local, or
    carried across phases.

    ``mfma_order="auto"`` (default) is one logical ``tt.dot``, lowered by the
    AMD backend to LLVM-visible MFMA intrinsics whose order the compiler owns:
    LLVM's schedulers, or the backend's MFMA scheduler when the kernel is
    compiled with ``schedule_hint="mfma-schedule"`` on gfx950. Every element
    type ``tl.dot`` accepts is accepted, and with no ``register_class`` the
    call is identical to ``tl.dot``. A register class is recorded on the dot
    as ``amdg.cd_regclass`` (``"a"`` or ``"v"``); the MFMA lowering then wraps
    each tile's accumulator in an empty inline asm with a tied ``"=a,0"`` /
    ``"=v,0"`` constraint, right before the tile's first MFMA and right after
    its last. No instruction is emitted. This is the mechanism of Gluon's
    ``gl.amd.cdna3.mfma(..., cd_regclass=...)``. The pins sit next to their
    own MFMAs, tile by tile, which is what lets LLVM drop the AGPR/VGPR copies
    around a large accumulator; anchoring the whole accumulator at one source
    point with :func:`amd_register_class_anchor` does not. A logical dot is
    phase-local by construction, so this order takes ``accumulator_role=
    "transient"`` only, and ``resident_operand`` and ``initialize`` do not
    apply. ``register_class`` is AMD-only and currently verified on gfx950.

    ``mfma_order="explicit"`` keeps the source order of the native MFMA
    fragment chains: one SSA chain per output fragment, updated in K-major,
    N-major, M-minor order, lowered to native ROCDL MFMA intrinsics. This is
    the lowering of :func:`amd_scheduled_mfma`, which is this call under its
    original name; see it for the full contract. ``accumulator_role`` selects
    the chain's lifetime; a persistent chain pins its accumulator in the
    ``register_class`` (``None`` is ``auto``, AGPRs) with side-effecting
    inline asm and gets completion waits where its results reach opaque
    consumers. ``resident_operand`` (``0`` or ``1``) selects the left or right
    input for AGPR placement on the persistent path, ``"unconstrained"`` leaves
    input placement to LLVM, and ``initialize=True``
    starts every chain from zero, ignoring ``acc``. The inputs must be
    matching BF16 or F16 dot operands with ``kWidth`` 4 or 8 and ``acc`` an
    F32 accumulator in the corresponding unit-tile MFMA layout;
    :func:`amd_mfma_commit` applies to the results as usual.

    ``a`` and ``b`` are the dot operands, ``acc`` the F32 accumulator.
    """
    register_class = tl._unwrap_if_constexpr(register_class)
    mfma_order = tl._unwrap_if_constexpr(mfma_order)
    accumulator_role = tl._unwrap_if_constexpr(accumulator_role)
    resident_operand = tl._unwrap_if_constexpr(resident_operand)
    initialize = tl._unwrap_if_constexpr(initialize)
    assert isinstance(a, tl.tensor) and isinstance(b, tl.tensor), "a and b must be distributed tensors"
    assert isinstance(acc, tl.tensor) and acc.type.is_block(), "acc must be a distributed tensor"
    assert register_class in (None, "agpr",
                              "vgpr"), f'register_class must be None, "agpr", or "vgpr", got {register_class!r}'
    assert mfma_order in ("auto", "explicit"), f'mfma_order must be "auto" or "explicit", got {mfma_order!r}'
    assert accumulator_role in ("transient",
                                "persistent"), ('accumulator_role must be either "transient" or "persistent"')
    assert resident_operand is None or resident_operand == "unconstrained" or (
        isinstance(resident_operand, int) and not isinstance(resident_operand, bool)
        and resident_operand in (0, 1)), 'resident_operand must be None, 0, 1, or "unconstrained"'
    assert isinstance(initialize, bool), "initialize must be a constexpr bool"
    if mfma_order == "explicit":
        resident_role = {None: "none", 0: "lhs", 1: "rhs", "unconstrained": "unconstrained"}[resident_operand]
        accumulator_class = "auto" if register_class is None else register_class
        handle = _semantic.builder.create_amd_scheduled_mfma(
            a.handle,
            b.handle,
            acc.handle,
            resident_role,
            accumulator_role,
            accumulator_class,
            initialize,
        )
        return tl.tensor(handle, acc.type)
    assert accumulator_role == "transient", (
        'mfma_order="auto" is a logical dot, phase-local by construction: it carries no persistent-chain '
        'contract. Pin the accumulator with register_class, or use mfma_order="explicit".')
    assert resident_operand is None and initialize is False, (
        'resident_operand and initialize apply to mfma_order="explicit" only')
    result = _semantic.dot(a, b, acc, input_precision=None, max_num_imprecise_acc=None, out_dtype=acc.dtype)
    if register_class is not None:
        assert _semantic.builder.options.backend_name == "hip", "register_class is only supported on AMD targets"
        cd_regclass = {"agpr": "a", "vgpr": "v"}[register_class]
        result.handle.set_attr("amdg.cd_regclass", _semantic.builder.get_string_attr(cd_regclass))
    return result


@tl.builtin
def amd_scheduled_mfma(
    a,
    b,
    acc,
    accumulator_role: tl.constexpr,
    resident_operand: tl.constexpr = None,
    accumulator_register_class: tl.constexpr = None,
    initialize: tl.constexpr = False,
    _semantic=None,
):
    """Update native CDNA3/CDNA4 MFMA fragments with explicit lifetime contracts.

    This is :func:`amd_dot` with ``mfma_order="explicit"`` under its original
    name (``accumulator_register_class`` is ``amd_dot``'s ``register_class``);
    both spellings lower identically. Unlike ``tl.dot``, which represents one
    logical matrix product and carries no accumulator-lifetime or
    register-class contract, this operation exposes independent native
    fragment chains in source order.

    With ``initialize=False``, computes ``acc + a @ b`` over native fragments.
    The operation keeps one SSA chain per output fragment and creates updates
    in K-major, N-major, M-minor order. LLVM determines the final instruction
    schedule. With ``initialize=True``, the first native K update starts from
    zero and the result is ``a @ b``; the supplied accumulator value is ignored.

    To interleave work between output subtiles, slice the corresponding input
    panels and use separate accumulator tensors and calls. Commit those chains
    before joining the subtiles for a consumer of the full output tile.

    ``accumulator_role`` changes lowering, not the numerical operation.
    ``"transient"`` describes a phase-local chain; ``"persistent"`` describes a
    chain carried across phases. Both roles use native ROCDL MFMA intrinsics,
    exposing arithmetic latency and hazards to LLVM.

    A persistent chain has two guarantees that a transient chain does not:

    * Lifetime and storage. The accumulator keeps one register class across
      phases. ``accumulator_register_class`` may select ``"agpr"`` or
      ``"vgpr"``, and persistent ``auto`` selects AGPRs. Accumulator tuples are
      pinned after all K updates; nonconstant input accumulators are also
      pinned before the updates when ``initialize`` is false. These
      side-effecting pins constrain compiler-side ordering.
    * Self-completion. Each result pin records the MFMA result hazard. Kernel
      chains with only native consumers and no calls retain empty pins that
      provide no hardware wait. If a persistent result reaches opaque inline
      assembly or an unmodeled escape, including through potentially aliasing
      memory reloads, without a sufficient explicit commit, affected result
      pins include a target-specific completion wait. Non-kernel helpers and
      functions with remaining calls conservatively complete every persistent
      result at its pin, including unused fragments.

    ``resident_operand`` is a separate operand-placement control, which only
    the persistent path applies. It does not change either guarantee above.
    ``None`` constrains both inputs to VGPRs. ``0`` or ``1`` constrains the
    left or right input to AGPRs and the other input to VGPRs.
    ``"unconstrained"`` adds no input constraints and leaves input placement
    to LLVM. An input constraint consumes its operand, so constraining an
    operand loaded from shared memory makes LLVM wait for that load at the
    constraint instead of at the MFMA.

    Functions containing persistent MFMAs also prefix nonempty opaque inline
    assembly with the largest required completion delay in that function. This
    includes pure assembly and writers unrelated to the result: register reuse
    can otherwise overlap an MFMA's in-flight accesses after a result becomes
    dead or partially unused. Keeping the delay inside the assembly preserves
    it through LLVM scheduling. Empty register pins and compiler-owned commits
    retain their separate handling. These conservative rules may add redundant
    waits around opaque code; MFMA arithmetic remains native, and the waits are
    not memory fences.

    The transient path does not apply these class constraints and leaves
    physical placement to LLVM; use :func:`amd_register_resident` for a hard
    source residency point. Use :func:`amd_mfma_commit` for explicit completion
    boundaries with live dependencies.

    CDNA3 retains its VGPR-only accumulator contract, so a persistent chain on
    gfx942 must pass ``accumulator_register_class="vgpr"``. The inputs must be
    matching BF16 or F16 dot operands with ``kWidth`` 4 or 8, and the accumulator
    must be F32 with the corresponding unit-tile MFMA layout. The logical K
    dimension must be a positive multiple of both the native instruction K and
    the dot-operand layout's K tile. On CDNA3, ``kWidth=8`` makes the operand tile
    span two native K fragments. All tensors must have the same rank, either two
    or three. Rank-three tensors have matching leading batch dimensions
    distributed over waves, with one batch per wave. All active lanes of a wave
    must execute the operation uniformly.
    """
    return amd_dot(
        a,
        b,
        acc,
        register_class=accumulator_register_class,
        mfma_order="explicit",
        accumulator_role=accumulator_role,
        resident_operand=resident_operand,
        initialize=initialize,
        _semantic=_semantic,
    )


@tl.builtin
def amd_scheduled_mfma_scaled(
    a,
    b,
    acc,
    a_scale,
    b_scale,
    a_format: tl.constexpr,
    b_format: tl.constexpr,
    accumulator_role: tl.constexpr = "transient",
    accumulator_register_class: tl.constexpr = None,
    initialize: tl.constexpr = False,
    a_scale_selector: tl.constexpr = None,
    b_scale_selector: tl.constexpr = None,
    _semantic=None,
):
    """Update native CDNA4 scaled-MFMA fragments.

    Scaled twin of :func:`amd_scheduled_mfma` for microscaling formats. ``a``
    and ``b`` may be typed FP8 tensors in matching opIdx 0/1 dot-operand
    layouts with ``kWidth`` 16, or i8 tensors with logical-value shapes (per
    lane, the first 24 of every 32 K-ordered values are dense-packed code bytes
    (32/24/16 per step for FP8/FP6/FP4) and the rest zero padding) in opIdx 0/1
    dot-operand layouts with ``kWidth`` 8 under an ``amd_mfma_layout`` with
    instruction shape 16x16x128 or 32x32x64, and
    ``a_scale``/``b_scale`` are either i8 E8M0 tensors in MFMA scale-layout
    order or packed i32 words with explicit byte selectors. Typed FP8 operands
    support transient or persistent accumulator chains and explicit AGPR or
    VGPR placement. Lowers to native ``v_mfma_scale_f32_*_f8f6f4`` ROCDL
    intrinsics in K-major, N-major, M-minor order with one SSA chain per output
    fragment.
    """
    a_format = tl._unwrap_if_constexpr(a_format)
    b_format = tl._unwrap_if_constexpr(b_format)
    initialize = tl._unwrap_if_constexpr(initialize)
    accumulator_role = tl._unwrap_if_constexpr(accumulator_role)
    accumulator_register_class = tl._unwrap_if_constexpr(accumulator_register_class)
    a_scale_selector = tl._unwrap_if_constexpr(a_scale_selector)
    b_scale_selector = tl._unwrap_if_constexpr(b_scale_selector)
    _formats = ("e4m3", "e5m2", "e2m3", "e3m2", "e2m1")
    assert a_format in _formats, f"a_format must be one of {_formats}, got {a_format!r}"
    assert b_format in _formats, f"b_format must be one of {_formats}, got {b_format!r}"
    assert isinstance(initialize, bool), "initialize must be a constexpr bool"
    assert accumulator_role in ("transient", "persistent"), \
        'accumulator_role must be "transient" or "persistent"'
    assert accumulator_register_class in (None, "agpr", "vgpr"), \
        'accumulator_register_class must be None, "agpr", or "vgpr"'
    packed_scales = a_scale.dtype in (tl.int32, tl.uint32)
    assert packed_scales == (b_scale.dtype in (tl.int32, tl.uint32)), \
        "scale operands must use matching packing"
    if packed_scales:
        selectors = (a_scale_selector, b_scale_selector)
        assert all(isinstance(selector, int) and not isinstance(selector, bool)
                   and 0 <= selector <= 3 for selector in selectors), \
            "packed i32 scales require selectors in [0, 3]"
    else:
        assert a_scale_selector is None and b_scale_selector is None, \
            "i8 scales do not accept packed byte selectors"
    handle = _semantic.builder.create_amd_scheduled_mfma_scaled(
        a.handle,
        b.handle,
        acc.handle,
        a_scale.handle,
        b_scale.handle,
        a_format,
        b_format,
        "none",
        accumulator_role,
        "auto" if accumulator_register_class is None else accumulator_register_class,
        initialize,
        -1 if a_scale_selector is None else a_scale_selector,
        -1 if b_scale_selector is None else b_scale_selector,
    )
    return tl.tensor(handle, acc.type)


@tl.builtin
def amd_mfma_commit(value, preserve=None, _semantic=None):
    """Apply an MFMA completion boundary and return every value unchanged.

    ``value`` is one rank-two or rank-three F32 MFMA-layout tensor or a nonempty
    tuple of independent results. An optional BF16 or F16 dot-operand
    ``preserve`` is threaded through the same boundary. To carry that dependency
    forward, consume its returned copy. A single value is returned directly; tuples keep the same
    arity; supplying ``preserve`` appends its returned copy to the result.

    With ``preserve``, F32 results cross the boundary in VGPRs and the preserved
    operand in AGPRs; without it, results cross in AGPRs. An AGPR-resident
    scheduled-MFMA result therefore cannot be committed together with
    ``preserve``. This is a target-specific wave-local hazard and liveness
    boundary, not a memory fence, workgroup barrier, or cross-wave wait.
    """
    single_value = isinstance(value, tl.tensor)
    values = (value, ) if single_value else value
    assert isinstance(values,
                      (tuple, tl.tuple)) and len(values) > 0, ("value must be a tensor or nonempty tensor tuple")
    assert all(isinstance(item, tl.tensor) for item in values), ("value must contain only tensors")
    assert preserve is None or isinstance(preserve, tl.tensor), ("preserve must be None or a tensor")
    inputs = tuple(values) + (() if preserve is None else (preserve, ))
    handles = _semantic.builder.create_amd_mfma_commit([item.handle for item in inputs])
    outputs = tuple(tl.tensor(handle, item.type) for handle, item in zip(handles, inputs))
    if preserve is None:
        return outputs[0] if single_value else outputs
    if single_value:
        return outputs[0], outputs[-1]
    return outputs


@tl.builtin
def require_layout(
    x,
    layout,
    pin: tl.constexpr = True,
    late_address_compute: tl.constexpr = False,
    _semantic=None,
):
    """Require a register tensor layout, optionally as a hard user anchor.

    With the default ``pin=True``, ``layout`` is wrapped as
    ``#tlx.user_layout`` (PinnedEncodingTrait), so downstream layout passes
    treat it as fixed. With ``pin=False``, the requirement remains
    optimizer-flexible and may be propagated or materialized as a conversion.

    Pinning a pointer tensor opts its global access out of coalescing: the
    compiler issues the load, store, atomic, or async global-to-local copy in
    the pinned layout even when that layout gives poor coalescing or
    vectorization. The same applies when only the offsets in ``base + offsets``
    are pinned, because layout reconciliation carries their pin through the
    pointer addition; call ``tlx.release_layout`` on the offsets first when
    the pin is only meant for index math.

    ``late_address_compute=True`` asks shared-memory-backed layout conversions
    to derive their addresses at this conversion. This is useful for a late
    epilogue conversion whose otherwise-cheap address expressions would remain
    live through a register-heavy loop.
    """
    layout = tl._unwrap_if_constexpr(layout)
    pin = tl._unwrap_if_constexpr(pin)
    late_address_compute = tl._unwrap_if_constexpr(late_address_compute)
    assert isinstance(pin, bool), f"pin must be a constexpr bool, got {type(pin).__name__}"
    assert isinstance(late_address_compute, bool), ("late_address_compute must be a constexpr bool, got "
                                                    f"{type(late_address_compute).__name__}")
    if isinstance(layout, tlx.layout):
        enc = layout.to_ir(_semantic.builder, x.shape, x.dtype)
    else:
        enc = layout.to_ir(_semantic.builder)
    handle = _semantic.builder.create_require_layout(
        x.handle,
        enc,
        pin=pin,
        late_address_compute=late_address_compute,
    )
    return tl.tensor(handle, x.type)


@tl.builtin
def release_layout(x, relaxed: tl.constexpr = False, _semantic=None):
    """Release a register tensor's explicit layout for a flexible consumer.

    The returned tensor has the same logical shape and element type as ``x``,
    but downstream operations may choose their own layout. With the default
    ``relaxed=False``, the release remains a strict boundary across layout
    optimization passes. Set ``relaxed=True`` for implementation-generated
    releases that layout optimization may remove.
    """
    relaxed = tl._unwrap_if_constexpr(relaxed)
    assert isinstance(relaxed, bool), f"relaxed must be a constexpr bool, got {type(relaxed).__name__}"
    assert isinstance(x, tl.tensor) and x.type.is_block(), "x must be a distributed tensor"
    handle = _semantic.builder.create_release_layout(x.handle, relaxed=relaxed)
    return tl.tensor(handle, x.type)


def require_nv_mma_shared_layout(x: tlx.buffered_tensor, swizzled: bool, _builder=None, fp4Padded: bool = False,
                                 fp6Padded: bool = False):
    assert isinstance(x.type.layout, tlx.shared_layout_encoding), "input must be a shared tensor"
    if isinstance(x.type.layout, tlx.shared_linear_layout_encoding):
        return _builder.create_require_layout(x.handle, x.type.layout.to_ir(_builder))
    rank = len(x.shape)
    layout = tlx.nv_mma_shared_layout_encoding(
        shape=x.shape,
        order=x.type.layout.order,
        elemType=x.dtype,
        numCTAsPerCGA=[1] * rank,
        numCTASplit=[1] * rank,
        numCTAOrder=list(reversed(range(rank))),
        fp4Padded=fp4Padded,
        swizzled=swizzled,
    )

    layout_handle = _builder.make_nv_mma_shared_encoding_attr(
        [int(x) for x in layout.shape],
        layout.order,
        layout.elemType.to_ir(_builder),
        layout.numCTAsPerCGA,
        layout.numCTASplit,
        layout.numCTAOrder,
        layout.fp4Padded,
        layout.swizzled,
        fp6Padded,
    )
    return _builder.create_require_layout(x.handle, layout_handle)


def require_dot_operand_layout(opnd: tl.tensor, opIdx, parent_layout, _builder=None):
    layout_handle = _builder.make_dot_operand_encoding_attr(opnd.handle, opIdx, parent_layout)
    return _builder.create_require_layout(opnd.handle, layout_handle)


def require_tmem_layout(src: tlx.buffered_tensor, col_stride: int, cta_mode: int = tlx.TMemCTAMode.DEFAULT,
                        _builder=None):
    assert (isinstance(src, tlx.buffered_tensor) and src.type.storage == tlx.storage_kind.tmem
            and isinstance(src.type.layout, tlx.tensor_memory_layout_encoding)), "input must be a TMEM tensor"
    old_layout = src.type.layout
    if old_layout.colStride != col_stride or old_layout.ctaMode != cta_mode:
        layout_handle = _builder.make_tensor_memory_encoding_attr(
            old_layout.blockM,
            old_layout.blockN,
            col_stride,
            old_layout.CTASplitM,
            old_layout.CTASplitN,
            cta_mode,
        )
        return _builder.create_require_layout(src.handle, layout_handle)
    # if the layout is already correct, return the original handle
    return src.handle


def require_tmem_scales_layout(
    src: tlx.buffered_tensor,
    cta_mode: int = tlx.TMemCTAMode.DEFAULT,
    _builder=None,
):
    """Require the requested tensor-memory scale layout for a TMEM tensor."""
    assert isinstance(
        src, tlx.buffered_tensor) and src.type.storage == tlx.storage_kind.tmem, ("input must be a TMEM tensor")
    layout = tlx.tensor_memory_scales_layout_encoding.make_default(cta_mode)
    layout_handle = layout.to_ir(_builder)
    return _builder.create_require_layout(src.handle, layout_handle)


@tl.builtin
def require_amd_wmma_layout(
        src,
        version: tl.constexpr = 3,
        transposed: tl.constexpr = True,
        warp_bases: tl.constexpr = ((0, 2), (2, 0)),
        reg_bases: tl.constexpr = ((0, 1), (1, 0)),
        instr_shape: tl.constexpr = (16, 16, 128),
        _semantic=None,
):
    """Pin a tensor to an explicit AMD WMMA register layout."""
    version = int(tl._unwrap_if_constexpr(version))
    transposed = bool(tl._unwrap_if_constexpr(transposed))
    warp_bases = [list(row) for row in tl._unwrap_if_constexpr(warp_bases)]
    reg_bases = [list(row) for row in tl._unwrap_if_constexpr(reg_bases)]
    instr_shape = list(tl._unwrap_if_constexpr(instr_shape))
    rank = len(src.shape)
    layout_handle = _semantic.builder.make_amd_wmma_encoding_attr(
        version,
        transposed,
        warp_bases,
        reg_bases,
        instr_shape,
        rank,
    )
    handle = _semantic.builder.create_require_layout(src.handle, layout_handle, pin=True)
    return tl.tensor(handle, src.type)


@tl.builtin
def dot_scaled(
    lhs,
    lhs_scale,
    lhs_format,
    rhs,
    rhs_scale,
    rhs_format,
    acc=None,
    fast_math=False,
    lhs_k_pack=True,
    rhs_k_pack=True,
    out_dtype=tl.float32,
    tiles_per_warp: tl.constexpr = None,
    fp6_packed: tl.constexpr = False,
    register_class: tl.constexpr = None,
    _semantic=None,
):
    """Call ``tl.dot_scaled`` with an optional AMD WMMA tile schedule.

    ``register_class`` (``None``, ``"agpr"`` or ``"vgpr"``) requests the
    register file of the MFMA accumulator input and result, as in
    :func:`amd_dot`; ``None`` leaves the choice to LLVM. It is AMD-only.
    """
    register_class = tl._unwrap_if_constexpr(register_class)
    assert register_class in (None, "agpr",
                              "vgpr"), f'register_class must be None, "agpr", or "vgpr", got {register_class!r}'
    result = tl.dot_scaled(
        lhs,
        lhs_scale,
        lhs_format,
        rhs,
        rhs_scale,
        rhs_format,
        acc,
        fast_math,
        lhs_k_pack,
        rhs_k_pack,
        out_dtype,
        fp6_packed=fp6_packed,
        _semantic=_semantic,
    )
    tiles_per_warp = tl._unwrap_if_constexpr(tiles_per_warp)
    if tiles_per_warp is not None:
        tiles_per_warp = [int(tile) for tile in tiles_per_warp]
        rank = len(result.shape)
        if len(tiles_per_warp) != rank:
            raise ValueError(f"tiles_per_warp requires {rank} entries, got {len(tiles_per_warp)}")
        if any(tile <= 0 for tile in tiles_per_warp):
            raise ValueError("tiles_per_warp entries must be positive")
        if any(tile & (tile - 1) for tile in tiles_per_warp):
            raise ValueError("tiles_per_warp entries must be powers of two")
        result.handle.set_attr(
            "amdg.wmma_tiles_per_warp",
            _semantic.builder.make_i32_array_attr(tiles_per_warp),
        )
    if register_class is not None:
        assert _semantic.builder.options.backend_name == "hip", "register_class is only supported on AMD targets"
        cd_regclass = {"agpr": "a", "vgpr": "v"}[register_class]
        result.handle.set_attr("amdg.cd_regclass", _semantic.builder.get_string_attr(cd_regclass))
    return result


def _get_use_acc_handle(use_acc: tl.constexpr | tl.tensor | None, _builder):
    if use_acc is None:
        return None
    assert isinstance(use_acc, tl.tensor) or isinstance(
        use_acc, tl.constexpr), (f"use_acc must be a tensor or constexpr, but got {type(use_acc)}")
    if isinstance(use_acc, tl.tensor):
        return use_acc.handle
    return _builder.get_int1(use_acc.value)


# async dot signature needs to be close to tl.dot as much as possible
@tl.builtin
def async_dot(
    A: tlx.buffered_tensor | tl.tensor,
    B: tlx.buffered_tensor,
    acc: tlx.buffered_tensor | tl.tensor | None = None,
    use_acc: tl.constexpr
    | tl.tensor = None,  # For blackwell, compute D = A @ B + D instead of D = A @ B. If None, default to True.
    pred=None,
    mBarriers: list[tlx.mbarrier] = [],
    two_ctas: bool = False,
    force_async: bool = False,
    input_precision=None,
    out_dtype=tl.float32,
    *,
    valid_n: tl.constexpr | None = None,
    valid_k: tl.constexpr | None = None,
    _semantic=None,
) -> tl.tensor:
    """
    Performs a warp-group matrix multiply-accumulate operation of two blocks and return the matrix product.

    This maps directly to NVIDIA Hopper’s wgmma.mma_async instructions, enabling high-throughput matrix multiplication
    across multiple warps within a warpgroup, or Blackwell's tcgen05.mma instruction.

    The operation computes:
        D = A @ B + C

    Where:

        A: A matrix tile held in registers or shared memory

        B: A matrix tile loaded from shared memory

        C is an accumulator tile in registers

        D is the output tile in registers

    input_precision can be one of: tf32, tf32x3, ieee.

    On SM90, ``valid_n`` can narrow the hardware WGMMA while retaining the
    padded shared operand and result shapes. Columns at or above ``valid_n``
    are zero, including when an accumulator is supplied.
    A may be held in shared memory or registers. B must be in shared memory.

    On SM90, ``valid_k`` restricts the reduction to the given prefix of K.
    It requires matching FP16 or BF16 shared operands and an aligned logical K.
    The shared operand shapes and pitches are preserved.
    """

    valid_n = tl._unwrap_if_constexpr(valid_n)
    valid_k = tl._unwrap_if_constexpr(valid_k)
    if valid_n is not None or valid_k is not None:
        width_arg = "valid_n" if valid_n is not None else "valid_k"
        assert (_semantic.builder.options.backend_name == "cuda"
                and cuda_parse_arch(_semantic.builder.options.arch) == 90), f"{width_arg} requires SM90"

    # Perform dot_precheck shared by tl.dot
    (A, B, acc_handle, input_precision, max_num_imprecise_acc,
     ret_ty) = _semantic.dot_precheck(A, B, acc, input_precision, None, None, out_dtype, two_ctas)

    cuda_compute_capability = int(cuda_parse_arch(_semantic.builder.options.arch))
    version = 5 if cuda_compute_capability >= 100 else 3

    M, K, N = A.shape[0], A.shape[1], B.shape[1]
    if valid_n is not None:
        assert type(valid_n) is int and 0 < valid_n < N and valid_n % 8 == 0, (
            "valid_n must be a positive constexpr multiple of 8 smaller than the logical N")
        valid_a = isinstance(A, tl.tensor) or (isinstance(A, tlx.buffered_tensor)
                                               and A.type.storage == tlx.storage_kind.smem)
        valid_b = isinstance(B, tlx.buffered_tensor) and B.type.storage == tlx.storage_kind.smem
        assert (valid_a and valid_b and A.dtype in (tl.float16, tl.bfloat16) and A.dtype == B.dtype
                and ret_ty.scalar == tl.float32), ("valid_n requires shared or register A, shared B, "
                                                   "matching FP16 or BF16 operands, and an FP32 accumulator")
        assert K % 16 == 0, "valid_n requires K to be a multiple of 16"
        assert _semantic.builder.options.num_ctas == 1 and not two_ctas, "valid_n requires a single logical CTA"

    if valid_k is not None:
        assert type(valid_k) is int and 0 < valid_k < K and valid_k % 16 == 0 and K % 16 == 0, (
            "valid_k must be a positive constexpr multiple of 16 smaller than the aligned logical K")
        assert (isinstance(A, tlx.buffered_tensor) and A.type.storage == tlx.storage_kind.smem
                and isinstance(B, tlx.buffered_tensor) and B.type.storage == tlx.storage_kind.smem
                and A.dtype in (tl.float16, tl.bfloat16)
                and A.dtype == B.dtype), ("valid_k requires matching shared FP16 or BF16 operands")

    # K is only lower-bounded: the lowering splits the K blocks across instructions,
    # so there is no maximum to enforce here.
    assert K >= 16, "K must be at least 16"
    if version == 5:
        # Blackwell tcgen05.mma (PTX ISA 9.3, Table 42): the per-CTA instruction shape
        # is M x N with M in {64, 128} and N a multiple of 8 in [8, 256]. With CTA
        # group 2 the logical M/N double across the two CTAs, but the per-CTA operand
        # tiles passed here still follow this rule.
        assert M in (64, 128), f"M must be 64 or 128 on Blackwell, but got {M}"
        assert 8 <= N <= 256 and N % 8 == 0, f"N must be a multiple of 8 in [8, 256], but got {N}"
    else:
        # Hopper wgmma.mma_async (PTX ISA 9.3): M is a multiple of 64 and N a multiple
        # of 8 in [8, 256].
        assert M % 64 == 0, f"M must be a multiple of 64 on Hopper, but got {M}"
        assert 8 <= N <= 256 and N % 8 == 0, f"N must be a multiple of 8 in [8, 256], but got {N}"

    # TODO. batched dot is not supported yet
    a_is_tmem = isinstance(A, tlx.buffered_tensor) and A.type.storage == tlx.storage_kind.tmem
    a_cta_mode = tlx.TMemCTAMode.DEFAULT
    acc_cta_mode = tlx.TMemCTAMode.DEFAULT
    if two_ctas and isinstance(acc, tlx.buffered_tensor) and acc.type.layout.blockM == 64:
        acc_cta_mode = tlx.TMemCTAMode.TwoCTA_RHS
        if a_is_tmem:
            a_cta_mode = tlx.TMemCTAMode.TwoCTA_LHS

    if isinstance(A, tlx.buffered_tensor) and A.type.storage == tlx.storage_kind.smem:
        A_handle = require_nv_mma_shared_layout(A, True, _semantic.builder)
    elif isinstance(A, tl.tensor):
        assert cuda_compute_capability < 100, "register operand is not supported on Blackwell"
        A_handle = A.handle
    else:
        # set colStride to 1 (packed) for A, and set cta_mode
        A_handle = require_tmem_layout(A, 1, a_cta_mode, _semantic.builder)

    B_handle = require_nv_mma_shared_layout(B, True, _semantic.builder)

    if version == 5:
        assert isinstance(A, tlx.buffered_tensor), "input must be a buffered tensor"
        # D needs colStride = 32 / bitwidth, see https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-packing-formats
        acc_handle = require_tmem_layout(acc, 1, acc_cta_mode, _semantic.builder)
        handles = [t.handle for t in mBarriers]
        is_async = force_async or len(handles) > 0
        use_acc_handle = _get_use_acc_handle(use_acc, _semantic.builder)
        # The builder wants an ir.value or None, so unwrap a tl.tensor pred.
        pred_handle = pred.handle if isinstance(pred, tl.tensor) else pred
        output = _semantic.builder.create_tcgen5_dot(A_handle, B_handle, acc_handle, use_acc_handle, pred_handle,
                                                     bool(two_ctas), handles, bool(is_async))
        return tl.tensor(output, tl.void)
    else:
        mma_layout = _semantic.builder.make_nv_mma_encoding_attr(A_handle, acc_handle, version, 0,
                                                                 _semantic.builder.options.num_warps)
        acc = _semantic.builder.create_require_layout(acc_handle, mma_layout)
        if isinstance(A, tl.tensor):
            A_handle = require_dot_operand_layout(A, 0, mma_layout, _semantic.builder)
        output = _semantic.builder.create_warp_group_dot(A_handle, B_handle, acc, input_precision,
                                                         max_num_imprecise_acc, True)
        if valid_n is not None:
            output.set_attr("tlx.wgmma_valid_n", _semantic.builder.get_int32_attr(valid_n))
        if valid_k is not None:
            output.set_attr("tlx.wgmma_valid_k", _semantic.builder.get_int32_attr(valid_k))
        # Keep the result flexible without creating a strict user boundary.
        output = _semantic.builder.create_release_layout(output, relaxed=True)
        return tl.tensor(output, ret_ty)


@tl.builtin
def async_dot_scaled(
    A: tlx.buffered_tensor,
    B: tlx.buffered_tensor,
    acc: tlx.buffered_tensor,
    A_scale: tlx.buffered_tensor,
    A_format: str,
    B_scale: tlx.buffered_tensor,
    B_format: str,
    use_acc: tl.constexpr
    | tl.tensor = None,  # For blackwell, compute D = A @ B + D instead of D = A @ B. If None, default to True.
    pred=None,
    mBarriers: list[tlx.mbarrier] = [],
    two_ctas: bool = False,
    force_async: bool = False,
    out_dtype=tl.float32,
    _semantic=None,
) -> tl.tensor:
    """
    Performs a warp-group asynchronous scaled matrix multiply-accumulate (MMA)
    using Blackwell's `tcgen05.mma` instruction. This primitive is available only
    on NVIDIA Blackwell GPUs.

    The operation computed is:

        D = (A * A_scale) @ (B * B_scale) + D   (if use_acc is True)
        D = (A * A_scale) @ (B * B_scale)       (if use_acc is False)

    Inputs
    ------
    A : tlx.buffered_tensor
        Tile of matrix A, resident in shared memory (SMEM) or tensor memory
        (TMEM).

    B : tlx.buffered_tensor
        Tile of matrix B, resident in shared memory.

    acc : tlx.buffered_tensor
        Accumulator tile D, stored in tensor memory (TMEM). Used as both input
        and output when `use_acc=True`.

    A_scale : tlx.buffered_tensor
        Per-block scaling factors for operand A, stored in SMEM or TMEM. MXFP4
        uses E8M0 scales over 32 values. NVFP4 uses block-16 scales, commonly
        E4M3FN; integer block-16 scales select the UE5M3 encoding. Lowering
        infers the scale kind and vector size from the tensor's element type and
        shape.

    A_format : str
        Element format string for operand A: "e2m1" for packed FP4, "e2m3"
        and "e3m2" for packed FP6, or "e4m3" and "e5m2" for FP8.
        FP6 in shared memory uses 16 packed values followed by four padding
        bytes per 16-byte container. TMA inserts this padding when loading
        dense global FP6; barrier byte counts exclude the padding. FP6 in
        tensor memory uses one value in the low six bits of each byte.

    B_scale : tlx.buffered_tensor
        Scaling factors for operand B, same semantics as A_scale.

    B_format : str
        Element format string for operand B, with the same options as A_format.

    use_acc : tl.constexpr | tl.tensor, optional
        If True, performs an accumulate (D = A@B + D).
        If False, overwrites (D = A@B).
        If None, the default behavior is hardware-dependent (typically True).

    pred : optional
        Optional predicate masking for partial/conditional execution.

    mBarriers : list[tlx.mbarrier]
        Optional mbarriers used to coordinate producer/consumer warp-groups
        when `async_dot_scaled` participates in a pipelined MMA schedule.

    two_ctas : bool
        If True, the op will execute a matmul across two contiguous CTAs,
        reading data distributed across the two CTAs. Default is False.

    out_dtype : tl.dtype
        Output accumulation type before final store (default: fp32).

    Returns
    -------
    tl.tensor
        A TMEM tensor representing the updated accumulator tile D.
    """

    cuda_compute_capability = int(cuda_parse_arch(_semantic.builder.options.arch))
    version = 5 if cuda_compute_capability >= 100 else 3
    assert version == 5, "async_dot_scaled is only available on Blackwell"

    supported_formats = {"e2m1", "e2m3", "e3m2", "e4m3", "e5m2"}
    A_format = tl._unwrap_if_constexpr(A_format)
    B_format = tl._unwrap_if_constexpr(B_format)
    assert A_format in supported_formats, f"Unsupported A_format: {A_format}"
    assert B_format in supported_formats, f"Unsupported B_format: {B_format}"
    A_type = _semantic._str_to_fp_type(A_format)
    B_type = _semantic._str_to_fp_type(B_format)

    M, K, N = A.shape[0], A.shape[1], B.shape[1]
    # PTX ISA 9.4 Table 50 supports aggregate M=128 for cta_group::2. TLX
    # represents each CTA's half as M=64 with a TwoCTA_RHS accumulator.
    is_two_cta_m64 = M == 64 and two_ctas and acc.type.layout.blockM == 64
    assert M == 128 or is_two_cta_m64, (f"M must be 128, or 64 with a matching two-CTA accumulator, but got {M}")
    if not is_two_cta_m64:
        assert K >= 16, "K must be at least 16"
        assert 8 <= N <= 256 and N % 8 == 0, f"N must be a multiple of 8 in [8, 256], but got {N}"

    assert isinstance(A, tlx.buffered_tensor), "input must be a buffered tensor"
    assert isinstance(B, tlx.buffered_tensor), "input must be a buffered tensor"
    assert B.type.storage == tlx.storage_kind.smem, "input must be a shared memory tensor"

    a_is_tmem = A.type.storage == tlx.storage_kind.tmem
    a_cta_mode = tlx.TMemCTAMode.DEFAULT
    acc_cta_mode = tlx.TMemCTAMode.DEFAULT
    if two_ctas and acc.type.layout.blockM == 64:
        acc_cta_mode = tlx.TMemCTAMode.TwoCTA_RHS
        if a_is_tmem:
            a_cta_mode = tlx.TMemCTAMode.TwoCTA_LHS

    # Require layout for A: SMEM or TMEM (mirroring async_dot's 3-way branch)
    is_A_fp4 = A_format == "e2m1"
    is_B_fp4 = B_format == "e2m1"
    is_mixed_precision = A_format != B_format
    # A mixed-precision (kind::mxf8f6f4) MMA reads an fp4 operand padded to one byte per value on Blackwell.
    # Rubin reads a K-major fp4 operand packed and then issues MMA_K = 64 instead of 32; it still needs the
    # padded layout for an MN-major operand, BLOCK_M = 64 or BLOCK_K = 32 (as AccelerateMatmul for tt.dot_scaled).
    logical_k = K * 2 if is_A_fp4 else K
    rubin_packed_fp4 = cuda_compute_capability == 107 and M == 128 and logical_k >= 64
    if A.type.storage == tlx.storage_kind.smem:
        A_k_major = getattr(A.type.layout, "order", (None, ))[0] == 1
        A_fp4Padded = is_A_fp4 and is_mixed_precision and not (rubin_packed_fp4 and A_k_major)
        A_handle = require_nv_mma_shared_layout(A, True, _semantic.builder, fp4Padded=A_fp4Padded, fp6Padded=A_format
                                                in ("e2m3", "e3m2"))
    else:
        assert a_is_tmem, "A must be in SMEM or TMEM"
        A_handle = require_tmem_layout(A, 1, a_cta_mode, _semantic.builder)

    # Require layout for B (always SMEM)
    B_k_major = getattr(B.type.layout, "order", (None, ))[0] == 0
    B_fp4Padded = is_B_fp4 and is_mixed_precision and not (rubin_packed_fp4 and B_k_major)
    B_handle = require_nv_mma_shared_layout(B, True, _semantic.builder, fp4Padded=B_fp4Padded, fp6Padded=B_format
                                            in ("e2m3", "e3m2"))

    # Handle scale tensors - can be in SMEM or TMEM (auto-detected from storage type)
    assert isinstance(A_scale, tlx.buffered_tensor), "A_scale must be a buffered tensor"
    assert isinstance(B_scale, tlx.buffered_tensor), "B_scale must be a buffered tensor"

    if A_scale.type.storage == tlx.storage_kind.tmem:
        A_scale_handle = require_tmem_scales_layout(A_scale, _builder=_semantic.builder)
    else:
        assert A_scale.type.storage == tlx.storage_kind.smem, "A_scale must be in SMEM or TMEM"
        A_scale_handle = require_nv_mma_shared_layout(A_scale, False, _semantic.builder)

    if B_scale.type.storage == tlx.storage_kind.tmem:
        b_scale_cta_mode = tlx.TMemCTAMode.TwoCTA_RHS if is_two_cta_m64 else tlx.TMemCTAMode.DEFAULT
        B_scale_handle = require_tmem_scales_layout(B_scale, b_scale_cta_mode, _semantic.builder)
    else:
        assert B_scale.type.storage == tlx.storage_kind.smem, "B_scale must be in SMEM or TMEM"
        B_scale_handle = require_nv_mma_shared_layout(B_scale, False, _semantic.builder)

    # D needs colStride = 32 / bitwidth, see https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-packing-formats
    acc_handle = require_tmem_layout(acc, 1, acc_cta_mode, _semantic.builder)
    bar_handles = [t.handle for t in mBarriers]
    is_async = force_async or len(bar_handles) > 0
    use_acc_handle = _get_use_acc_handle(use_acc, _semantic.builder)
    # The builder wants an ir.value or None, so unwrap a tl.tensor pred.
    pred_handle = pred.handle if isinstance(pred, tl.tensor) else pred
    output = _semantic.builder.create_tcgen5_dot_scaled(
        A_handle,
        B_handle,
        acc_handle,
        A_scale_handle,
        B_scale_handle,
        A_type,
        B_type,
        use_acc_handle,
        pred_handle,
        bool(two_ctas),
        bar_handles,
        bool(is_async),
    )
    return tl.tensor(output, tl.void)


@tl.builtin
def async_dot_wait(
    pendings: tl.constexpr,
    inp,
    _semantic=None,
):
    """
    Wait for completion of prior asynchronous dot operations.
    Each input must be the tensors corresponding to the async dot ops that we're
    waiting on. A tuple of inputs is waited on together and returns a tuple; it
    may include the shared-memory operands the dots read, which stay live until
    the wait.
    """
    pendings = tl._unwrap_if_constexpr(pendings)
    inputs = list(inp.values) if isinstance(inp, tl.tuple) else [inp]
    handles = _semantic.builder.create_warp_group_dot_wait([x.handle for x in inputs], pendings)
    outputs = []
    for x, handle in zip(inputs, handles):
        if isinstance(x, tlx.buffered_tensor):
            outputs.append(tlx.buffered_tensor(handle, x.dtype, x.shape, x.type.num, x.type.storage, x.type.layout))
        else:
            outputs.append(tl.tensor(handle, x.type))
    return tl.tuple(outputs) if isinstance(inp, tl.tuple) else outputs[0]


@tl.builtin
def tcgen05_commit(
    mBarrier: tlx.mbarrier,
    two_ctas: bool = False,
    _semantic=None,
) -> tl.tensor:
    """
    Make the mbarrier track the completion of all prior asynchronous tcgen5 operations.
    NOTE: DO NOT use the same mBarrier passed to async_dot. This op needs a separate dedicated mBarrier.
    """
    if not two_ctas:
        pred_handle = _semantic.builder.get_int1(True)
    else:
        # cluster_cta_rank() % 2 == 0
        cta_rank = _semantic.builder.create_cluster_cta_rank()
        mod_result = _semantic.builder.create_urem(cta_rank, _semantic.builder.get_int32(2))
        pred_handle = _semantic.builder.create_icmpEQ(mod_result, _semantic.builder.get_int32(0))
    return tl.tensor(_semantic.builder.create_tcgen05_commit(mBarrier.handle, pred_handle), tl.void)
