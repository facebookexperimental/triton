import copy
import warnings
from typing import Optional, overload, Tuple

import triton.language.core as tl
from triton._C.libtriton import ir

from . import types as tlx
from .mma_ops import require_nv_mma_shared_layout
from .types import storage_kind
from .utility import cuda_parse_arch, is_amd_tdm_target


def _assert_blackwell_for_tmem(arch):
    capability = int(cuda_parse_arch(arch))
    assert capability >= 100, "tmem is only available on Blackwell"


def _verify_buffer_ops(ptr, offsets, mask=None, other=None):
    """Validate arguments for AMD buffer load/store operations."""
    assert ptr.type.is_ptr(), "ptr must be a scalar pointer type"
    assert offsets.type.is_block(), "offsets must be a tensor type"
    assert offsets.dtype.is_int32() or offsets.dtype.is_uint32(), \
        "offsets element type must be int32 or uint32"
    if other is not None:
        assert mask is not None, "when other is set, mask must also be set"


def _mark_explicit_layout_contiguity(handle, offsets, contiguity, builder):
    # The author chose both this register layout and the contiguous register
    # groups in it, which need not be neighbours in the tensor (for example,
    # swizzled physical offsets). Compiler-chosen layouts get no marker and
    # must establish the groups themselves at lowering.
    if contiguity > 1 and builder.has_explicit_layout(offsets.handle):
        handle.set_attr("tlx.explicit_layout_contiguity", builder.get_unit_attr())
        handle.set_attr("tlx.preserve_layout", builder.get_unit_attr())


@tl.builtin
def assume_uniform(value, _semantic=None):
    """
    Assert that a scalar holds the same value in every lane of the wave.

    Returns `value` unchanged. On AMD this emits amdg.assume_uniform, lowered to
    `v_readfirstlane`. On other backends it is a no-op.

    AMD buffer ops keep their base pointer in the scalar (SGPR) resource
    descriptor, so it has to be wave-uniform. When the backend cannot prove that
    it is (most commonly because the pointer was loaded from memory), it falls
    back to a per-lane waterfall loop around every access.

    Args:
        value: Scalar pointer, or a 16/32/64-bit integer or float. Narrower
            types are not supported by `v_readfirstlane`.
    """
    ty = value.type
    assert ty.is_ptr() or ty.primitive_bitwidth >= 16, \
        f"assume_uniform expects a scalar pointer or a 16/32/64-bit value, got {ty}"
    if _semantic.builder.options.backend_name != "hip":
        return value
    return tl.tensor(_semantic.builder.create_assume_uniform(value.handle), ty)


@tl.builtin
def buffer_load(
    ptr,
    offsets,
    mask=None,
    other=None,
    cache=None,
    contiguity=1,
    _semantic=None,
):
    """
    AMD buffer load from global memory via a scalar base pointer and a tensor
    of i32 element offsets. Loads data directly into registers.

    Directly emits amdg.buffer_load. The ConvertTritonToTritonGPU pass adds
    tensor encoding, and the AMD backend lowers it to LLVM.

    Args:
        ptr: Global memory scalar base pointer.
        offsets: Tensor of i32 element offsets.
        mask: Optional bool tensor for predicated loads.
        other: Optional tensor/scalar providing default values for masked elements.
        cache: Optional cache modifier string.
        contiguity: Trusted positive power-of-two width of each contiguous
            per-thread register group. It must divide the number of elements
            owned by each thread. A compiler-chosen layout must provide
            the full width; compilation fails rather than narrowing
            it if it cannot. Pin ``offsets`` with ``tlx.require_layout`` to
            choose a different register layout explicitly.
    """
    _verify_buffer_ops(ptr, offsets, mask, other)

    contiguity = tl._unwrap_if_constexpr(contiguity)
    assert (isinstance(contiguity, int) and not isinstance(contiguity, bool) and contiguity > 0
            and (contiguity & (contiguity - 1)) == 0), f"contiguity must be a positive power of two, got {contiguity!r}"

    mask = tl._unwrap_if_constexpr(mask)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
        mask = _semantic.cast(mask, tl.int1)
        offsets, mask = _semantic.broadcast_impl_value(offsets, mask)

    other = tl._unwrap_if_constexpr(other)
    if other is not None:
        other = _semantic.to_tensor(other)
        other = _semantic.cast(other, ptr.type.scalar.element_ty)
        offsets, other = _semantic.broadcast_impl_value(offsets, other)

    mask_handle = mask.handle if mask is not None else None
    other_handle = other.handle if other is not None else None
    cache_modifier = _semantic._str_to_load_cache_modifier(cache) if cache else ir.CACHE_MODIFIER.NONE

    ret_ty = tl.block_type(ptr.type.scalar.element_ty, offsets.type.get_block_shapes())
    handle = _semantic.builder.create_buffer_load(
        ptr.handle,
        offsets.handle,
        mask_handle,
        other_handle,
        cache_modifier,
        contiguity,
    )
    if contiguity > 1:
        handle.set_attr("tlx.preserve_layout", _semantic.builder.get_unit_attr())
    _mark_explicit_layout_contiguity(handle, offsets, contiguity, _semantic.builder)
    return tl.tensor(handle, ret_ty)


@tl.builtin
def buffer_store(
    stored_value,
    ptr,
    offsets,
    mask=None,
    cache=None,
    contiguity=1,
    _semantic=None,
):
    """
    AMD buffer store to global memory via a scalar base pointer and a tensor
    of i32 element offsets.

    Directly emits amdg.buffer_store. The ConvertTritonToTritonGPU pass adds
    tensor encoding, and the AMD backend lowers it to LLVM.

    Args:
        stored_value: Tensor to store.
        ptr: Global memory scalar base pointer.
        offsets: Tensor of i32 element offsets.
        mask: Optional bool tensor for predicated stores.
        cache: Optional cache modifier string.
        contiguity: Trusted positive power-of-two lower bound on contiguous
            elements available for vectorization. It must divide the number
            of elements owned by each thread and cannot exceed the physical
            contiguity of the selected layout. Every vector group must also
            share one mask predicate. When greater than one, ``stored_value``
            must first be pinned with ``tlx.require_layout``.
    """
    _verify_buffer_ops(ptr, offsets, mask)

    contiguity = tl._unwrap_if_constexpr(contiguity)
    assert (isinstance(contiguity, int) and not isinstance(contiguity, bool) and contiguity > 0
            and (contiguity & (contiguity - 1)) == 0), f"contiguity must be a positive power of two, got {contiguity!r}"
    assert (contiguity == 1 or _semantic.builder.has_pinned_layout(stored_value.handle)), (
        "buffer_store contiguity > 1 requires stored_value to be pinned with tlx.require_layout")

    mask = tl._unwrap_if_constexpr(mask)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
        mask = _semantic.cast(mask, tl.int1)

    if mask is None:
        offsets, stored_value = _semantic.broadcast_impl_value(offsets, stored_value)
    else:
        offsets, stored_value = _semantic.broadcast_impl_value(offsets, stored_value)
        offsets, mask = _semantic.broadcast_impl_value(offsets, mask)

    mask_handle = mask.handle if mask is not None else None
    cache_modifier = _semantic._str_to_store_cache_modifier(cache) if cache else ir.CACHE_MODIFIER.NONE

    _semantic.builder.create_buffer_store(
        stored_value.handle,
        ptr.handle,
        offsets.handle,
        mask_handle,
        cache_modifier,
        contiguity,
    )


@tl.builtin
def buffer_atomic_add(
    ptr,
    offsets,
    value,
    mask=None,
    sem=None,
    scope=None,
    contiguity=1,
    _semantic=None,
):
    """
    AMD buffer atomic add from a scalar global pointer and i32 tensor offsets.

    Unlike a generic tensor-of-pointers atomic, this directly preserves the
    scalar resource descriptor. ``contiguity`` is a trusted per-thread
    adjacency width used to select packed atomics; values greater than one
    also anchor the selected layout so later optimization cannot invalidate
    that promise. A compiler-chosen layout must provide the full width, or
    compilation fails. FP16 and BF16 atomics require width two,
    including a mask that is uniform across each adjacent pair.
    ``scope="cluster"`` opts into gfx1250 shader-engine scope: the caller
    must launch every workgroup updating the same location in one cluster.
    """
    _verify_buffer_ops(ptr, offsets, mask)

    contiguity = tl._unwrap_if_constexpr(contiguity)
    assert (isinstance(contiguity, int) and not isinstance(contiguity, bool) and contiguity > 0
            and (contiguity & (contiguity - 1)) == 0), f"contiguity must be a positive power of two, got {contiguity!r}"

    element_ty = ptr.type.scalar.element_ty
    supported_type = (element_ty.is_standard_floating()
                      or (element_ty.is_int() and element_ty.primitive_bitwidth in (32, 64)))
    assert supported_type, "buffer_atomic_add supports only f16, bf16, f32, f64, i32, and i64 values"

    value = _semantic.to_tensor(tl._unwrap_if_constexpr(value))
    value = _semantic.cast(value, element_ty)
    offsets, value = _semantic.broadcast_impl_value(offsets, value)

    mask = tl._unwrap_if_constexpr(mask)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
        mask = _semantic.cast(mask, tl.int1)
        offsets, mask = _semantic.broadcast_impl_value(offsets, mask)

    atomic_op = ir.ATOMIC_OP.FADD if value.dtype.is_floating() else ir.ATOMIC_OP.ADD
    semantic = _semantic._str_to_sem(sem)
    scope = tl._unwrap_if_constexpr(scope)
    cluster_scope = scope == "cluster"
    sync_scope = _semantic._str_to_scope("gpu" if cluster_scope else scope)
    handle = _semantic.builder.create_buffer_atomic_rmw(
        atomic_op,
        ptr.handle,
        offsets.handle,
        value.handle,
        semantic,
        sync_scope,
        mask.handle if mask is not None else None,
        contiguity,
        cluster_scope,
    )
    if contiguity > 1:
        # Lowering trusts this width as a per-thread adjacency guarantee.
        # Keep layout optimization from retagging the operation after that
        # guarantee was established.
        handle.set_attr("tlx.preserve_layout", _semantic.builder.get_unit_attr())
    _mark_explicit_layout_contiguity(handle, offsets, contiguity, _semantic.builder)
    return tl.tensor(handle, value.type)


@tl.builtin
def buffer_atomic_load(
    ptr,
    offsets,
    mask=None,
    sem=None,
    scope=None,
    load_all_lanes=False,
    _semantic=None,
):
    """
    AMD buffer atomic load from a scalar global pointer and i32 tensor offsets.

    Masked-off and out-of-bounds elements read zero. By default, one thread
    loads each logical element and the compiler distributes that value to
    every register replicating the element, so all replicas agree;
    ``sem`` then defaults to ``"acquire"``.

    With ``load_all_lanes=True``, every thread owning a register copy issues
    its own load instead, across lanes, waves and CTAs alike, and the result
    needs no shuffle, shared-memory broadcast, or barrier. That form only
    supports ``sem="relaxed"`` (its default), and it orders nothing: replicas
    may observe different values while another agent is updating memory, so
    use it only in a protocol that accepts that, such as repeating the load
    until each owner's copy carries an expected tag. After such a poll
    succeeds, the caller still needs whatever fence, barrier, or acquire its
    protocol requires before reading the published data. Pin ``offsets`` with
    ``tlx.require_layout`` when the owners matter.
    """
    _verify_buffer_ops(ptr, offsets, mask)

    load_all_lanes = tl._unwrap_if_constexpr(load_all_lanes)
    assert isinstance(load_all_lanes, bool), f"load_all_lanes must be a bool, got {load_all_lanes!r}"
    sem = tl._unwrap_if_constexpr(sem)
    if sem is None:
        sem = "relaxed" if load_all_lanes else "acquire"
    assert sem in ("acquire", "relaxed"), f'buffer_atomic_load sem must be "acquire" or "relaxed", got {sem!r}'
    assert not load_all_lanes or sem == "relaxed", "buffer_atomic_load load_all_lanes requires relaxed semantics"

    mask = tl._unwrap_if_constexpr(mask)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
        mask = _semantic.cast(mask, tl.int1)
        offsets, mask = _semantic.broadcast_impl_value(offsets, mask)

    element_ty = ptr.type.scalar.element_ty
    handle = _semantic.builder.create_buffer_atomic_load(
        ptr.handle,
        offsets.handle,
        _semantic._str_to_sem(sem),
        _semantic._str_to_scope(tl._unwrap_if_constexpr(scope)),
        mask.handle if mask is not None else None,
        load_all_lanes,
    )
    return tl.tensor(handle, tl.block_type(element_ty, offsets.type.get_block_shapes()))


@tl.builtin
def buffer_load_to_local(
    dest: tlx.buffered_tensor,
    ptr,
    offsets,
    mask=None,
    other=None,
    cache_modifier: str = "",
    contiguity=1,
    _semantic=None,
) -> tlx.async_token:
    """
    AMD buffer load from global memory directly to local (shared) memory
    via a scalar base pointer and a tensor of i32 element offsets.

    Directly emits amdg.buffer_load_to_local. The ConvertTritonToTritonGPU pass
    adds tensor encoding, and the AMD backend lowers it to LLVM.

    This lowers to a single direct-to-LDS hardware copy, which fails to lower with
    a compile-time error unless the following requirements are met:
    - Each thread's load must reach a supported direct-to-LDS width (32 or 128
      bits, e.g. 2 or 8 fp16 elements). A smaller vectorization cannot be lowered.
    - The alignment needed for that width must be statically provable or
      guaranteed by `contiguity`.
    - If `mask` is given it must be aligned to the vector width: each group of
      (vector width) consecutive mask values must be identical. When analysis
      cannot prove this for a dynamic boundary, `contiguity` is a trusted
      assertion that the pointer, offsets, and mask satisfy that width.

    Args:
        dest: Destination buffer in shared memory (buffered_tensor).
        ptr: Global memory scalar base pointer.
        offsets: Tensor of i32 element offsets.
        mask: Optional bool tensor for predicated loads.
        other: Optional tensor/scalar providing default values for masked elements.
        cache_modifier: Cache modifier string (default "").
        contiguity: Trusted positive power-of-two width of each contiguous
            per-thread register group, including mask uniformity. It must
            divide the number of elements owned by each thread and be legal
            for the destination shared-memory layout. A compiler-chosen
            layout must provide the full width; compilation fails
            rather than narrowing it if it cannot. Values greater
            than one require ``dest`` to be the allocation itself or a direct
            ``local_view`` of a user-pinned padded shared-memory layout.
    """
    _verify_buffer_ops(ptr, offsets, mask, other)

    contiguity = tl._unwrap_if_constexpr(contiguity)
    assert (isinstance(contiguity, int) and not isinstance(contiguity, bool) and contiguity > 0
            and (contiguity & (contiguity - 1)) == 0), f"contiguity must be a positive power of two, got {contiguity!r}"

    mask = tl._unwrap_if_constexpr(mask)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
        mask = _semantic.cast(mask, tl.int1)
        offsets, mask = _semantic.broadcast_impl_value(offsets, mask)

    other = tl._unwrap_if_constexpr(other)
    if other is not None:
        other = _semantic.to_tensor(other)
        other = _semantic.cast(other, ptr.type.scalar.element_ty)
        offsets, other = _semantic.broadcast_impl_value(offsets, other)

    mask_handle = mask.handle if mask is not None else None
    other_handle = other.handle if other is not None else None
    cache_mod = _semantic._str_to_load_cache_modifier(cache_modifier) if cache_modifier else ir.CACHE_MODIFIER.NONE

    handle = _semantic.builder.create_buffer_load_to_local(dest.handle, ptr.handle, offsets.handle, mask_handle,
                                                           other_handle, cache_mod, contiguity)
    _mark_explicit_layout_contiguity(handle, offsets, contiguity, _semantic.builder)
    return tlx.async_token(handle)


@tl.builtin
def zeros(
    shape: tuple,
    dtype: tl.dtype,
    layout: tl.constexpr = None,
    _semantic=None,
):
    """Create a zero tensor with an optional explicit register layout.

    Triton's regular ``tl.zeros`` intentionally creates an unresolved block
    tensor.  Gluon MFMA code instead materializes its accumulator directly in
    the MFMA layout; the layout-aware form keeps that constant from requiring a
    later conversion (and is useful for TLX AMD dot probes and kernels).
    """
    shape = [tl._unwrap_if_constexpr(s) for s in tl._unwrap_if_constexpr(shape)]
    dtype = tl._unwrap_if_constexpr(dtype)
    if layout is None:
        return _semantic.full(shape, 0, dtype)
    layout = tl._unwrap_if_constexpr(layout)
    assert isinstance(layout, tlx.layout_encoding), "zeros layout must be a TLX layout encoding"
    scalar = _semantic.scalar_constant(0, dtype)
    encoding = layout.to_ir(_semantic.builder, shape, dtype)
    handle = _semantic.builder.create_splat_with_layout(shape, dtype.to_ir(_semantic.builder), encoding, scalar.handle)
    return tl.tensor(handle, tl.block_type(dtype, shape))


@tl.builtin
def storage_alias_spec(
    storage: tlx.storage_kind = tlx.storage_kind.smem,
    buffer_size_bytes: Optional[tl.constexpr] = None,
    _semantic=None,
) -> tlx.storage_alias_spec:
    """
    Create a storage alias specification.

    This function creates a storage alias specification that can be referenced by
    multiple `local_alloc` calls via the `reuse` parameter. Unlike directly
    passing a `buffered_tensor` to `reuse`, using a `storage_alias_spec` makes
    all referencing allocations equal peers with no primary owner.

    The storage alias spec can be either unsized or sized:

    - **Unsized (default)**: The compiler sets the buffer size to accommodate
      the largest allocation that references it.
    - **Sized**: The user specifies an explicit size, and the compiler verifies
      all referencing allocations fit within this size.

    All attributes of the returned object are immutable after construction.

    Args:
        storage: The storage kind for this buffer. Must be `smem` or `tmem`.
            All `local_alloc` calls that reference this `storage_alias_spec`
            must use the same storage kind. `smemCluster` is not supported.
        buffer_size_bytes: Optional explicit size in bytes. If provided, must
            be a compile-time constant (`tl.constexpr`). The compiler will
            verify that all referencing allocations fit within this size.
            This value is immutable after construction.
        _semantic: Internal parameter for Triton semantics.

    Returns:
        A `storage_alias_spec` object that can be passed to `local_alloc` via
        the `reuse` parameter.

    Raises:
        ValueError: If storage is not a valid `storage_kind`.
        ValueError: If storage is `smemCluster` (not supported).
        ValueError: If buffer_size_bytes is not a compile-time constant.
        ValueError: If buffer_size_bytes is not positive.

    Example:
        # Create an unsized storage alias spec (size determined by largest user)
        alias_spec = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)

        # Create a sized storage alias spec with explicit size
        alias_spec = tlx.storage_alias_spec(
            storage=tlx.storage_kind.tmem,
            buffer_size_bytes=16384,
        )

        # Use with local_alloc (Phase 2 - not yet implemented)
        # buf_a = tlx.local_alloc(..., reuse=alias_spec)
        # buf_b = tlx.local_alloc(..., reuse=alias_spec)
    """
    # Validate storage kind
    if not isinstance(storage, tlx.storage_kind):
        raise ValueError(f"storage must be a tlx.storage_kind, got {type(storage)}")

    # smemCluster is not supported
    if storage == tlx.storage_kind.smemCluster:
        raise ValueError("smemCluster storage is not supported for storage_alias_spec")

    # Validate and unwrap buffer_size_bytes if provided
    unwrapped_size = None
    if buffer_size_bytes is not None:
        unwrapped_size = tl._unwrap_if_constexpr(buffer_size_bytes)
        if unwrapped_size <= 0:
            raise ValueError(f"buffer_size_bytes must be positive, got {unwrapped_size}")

    # Create IR operation
    handle = _semantic.builder.create_storage_alias_spec(
        storage.value,
        unwrapped_size,
    )

    # Return wrapper object (immutable)
    return tlx.storage_alias_spec(
        handle=handle,
        storage=storage,
        buffer_size_bytes=unwrapped_size,
    )


def _create_tmem_compatible_tensor_layout_encoding(
    builder,
    tensor: tlx.buffered_tensor,
):
    return builder.make_dummy_register_layout_attr(list(tensor.shape), tensor.dtype.to_ir(builder), True)


@tl.builtin
def local_alloc(
    shape: tuple,
    dtype: tl.dtype,
    num: tl.constexpr,
    storage: tlx.storage_kind = tlx.storage_kind.smem,
    reuse: Optional[tlx.buffered_tensor | tlx.storage_alias_spec] = None,
    layout: Optional[tlx.layout_encoding] = None,
    _semantic=None,
) -> tlx.buffered_tensor:
    """
    Allocates buffer in shared memory and return a view of the buffer.

    Args:
        shape: Shape of each buffer (excluding the num dimension).
        dtype: Data type of the buffer elements.
        num: Number of buffers to allocate (compile-time constant).
        storage: Storage kind (smem or tmem).
        reuse: Optional buffer reuse specification:
            - buffered_tensor: Reuse an existing buffer's memory (legacy).
            - storage_alias_spec: Reference a storage alias specification.
        layout: Optional memory (storage) layout encoding.

    Returns:
        A buffered_tensor representing the allocated buffers.

    Raises:
        ValueError: If reuse storage kind doesn't match the specified storage.
    """
    if storage == tlx.storage_kind.tmem:
        _assert_blackwell_for_tmem(_semantic.builder.options.arch)

    if not isinstance(num, tl.constexpr):
        user_error = """
`num` must be a constexpr without introducing any `ast.Assign` nodes,
otherwise its value will be wrapped as `tensor.handle`.
For example, following will fail because `num` will be promoted to tl.tensor by semantics.py
in visit_Assign
    num = tl.constexpr(2)
    local_alloc(..., num=num)

To bypass, rewrite it to `local_alloc(..., num=tl.constexpr(2))` or `local_alloc(..., num=2)`
        """
        raise ValueError(user_error)

    unwrapped_shape = [tl._unwrap_if_constexpr(dim) for dim in shape]
    unwrapped_num = tl._unwrap_if_constexpr(num)
    full_shape = [unwrapped_num] + unwrapped_shape
    dtype = tl._unwrap_if_constexpr(dtype)
    elem_type = dtype.to_ir(_semantic.builder)
    if layout is None:
        if storage == tlx.storage_kind.smem:
            if len(shape) == 1:
                layout = tlx.layout(tlx.swizzled_layout.make_default(rank=len(shape)))
                layout._tlx_default = True
                layout_handle = _semantic.builder.make_swizzled_shared_encoding_attr(
                    layout.vectorSize,
                    layout.perPhase,
                    layout.maxPhase,
                    layout.order,
                    layout.numCTAsPerCGA,
                    layout.numCTASplit,
                    layout.numCTAOrder,
                )
            elif _semantic.builder.options.arch.startswith("gfx"):
                layout = tlx.layout(tlx.swizzled_layout.make_default(rank=len(shape)))
                layout._tlx_default = True
                layout_handle = _semantic.builder.make_swizzled_shared_encoding_attr(
                    layout.vectorSize,
                    layout.perPhase,
                    layout.maxPhase,
                    layout.order,
                    layout.numCTAsPerCGA,
                    layout.numCTASplit,
                    layout.numCTAOrder,
                )
            else:
                layout = tlx.nv_mma_shared_layout_encoding.make_default(shape, dtype)
                layout_handle = _semantic.builder.make_nv_mma_shared_encoding_attr(
                    [int(x) for x in layout.shape],
                    layout.order,
                    layout.elemType.to_ir(_semantic.builder),
                    layout.numCTAsPerCGA,
                    layout.numCTASplit,
                    layout.numCTAOrder,
                    layout.fp4Padded,
                    layout.swizzled,
                )
        else:
            # For sub-16-bit element types:
            # - FP8 data tiles get a proper TMEM layout (used as MMA operands)
            # - Scales (uint8/int8/E8M0) use a dummy layout resolved during propagation
            if dtype.primitive_bitwidth < 16:
                if dtype.is_fp8() and dtype != tl.float8e8m0fnu:
                    layout = tlx.tensor_memory_layout_encoding.make_default(shape)
                else:
                    layout = tlx.DummyTMEMLayoutEncoding()
            else:
                layout = tlx.tensor_memory_layout_encoding.make_default(shape)
            layout_handle = layout.to_ir(_semantic.builder)
    else:
        layout = tl._unwrap_if_constexpr(layout)
        if storage == tlx.storage_kind.smem:
            # A CuTe swizzled_layout (Swizzle<B,M,S>) needs the buffer shape to resolve
            # its perPhase; do it now that shape is known.
            if isinstance(layout, tlx.swizzled_layout):
                layout = layout._to_encoding(unwrapped_shape)
            if not isinstance(layout, tlx.shared_layout_encoding):
                raise TypeError(f"`layout` must be a tlx.shared_layout_encoding, got {type(layout).__name__}")
            layout_handle = layout.to_ir(_semantic.builder)
            # This is an explicit, user-pinned layout: wrap it so layout propagation
            # respects it (does not retag the buffer to satisfy a consumer). The
            # wrapper is unwrapped back to `layout_handle` by tlx-resolve-placeholder-layouts.
            if not getattr(layout, "_tlx_default", False):
                layout = copy.copy(layout)
                layout._tlx_user_pinned = True
                layout_handle = _semantic.builder.make_user_layout_attr(layout_handle)
        elif isinstance(
                layout,
            (
                tlx.tensor_memory_layout_encoding,
                tlx.tensor_memory_scales_layout_encoding,
            ),
        ):
            layout_handle = layout.to_ir(_semantic.builder)
        else:
            raise TypeError("`layout` for tensor memory must be a tlx.tensor_memory_layout_encoding "
                            "or tlx.tensor_memory_scales_layout_encoding, "
                            f"got {type(layout).__name__}")

    alias_handle = None
    shared_buffer_handle = None
    if reuse:
        if isinstance(reuse, tlx.buffered_tensor):
            # Legacy behavior: reuse an existing buffer's memory
            # verify that the reuse tensor has the same storage
            if reuse.type.storage != storage:
                raise ValueError("reuse tensor has different storage")
            alias_handle = reuse.handle
        elif isinstance(reuse, tlx.storage_alias_spec):
            # New behavior: reference a storage alias specification
            if reuse.storage != storage:
                raise ValueError(f"storage_alias_spec storage ({reuse.storage.value}) "
                                 f"doesn't match local_alloc storage ({storage.value})")
            shared_buffer_handle = reuse.handle
        else:
            raise ValueError(f"reuse must be a buffered_tensor or storage_alias_spec, got {type(reuse)}")

    if storage == tlx.storage_kind.smem:
        tensor_handle = _semantic.builder.create_local_alloc(full_shape, elem_type, layout_handle, alias_handle,
                                                             shared_buffer_handle)
    else:
        tensor_handle = _semantic.builder.create_tmem_alloc(full_shape, elem_type, layout_handle, alias_handle,
                                                            shared_buffer_handle)

    return tlx.buffered_tensor(tensor_handle, dtype, unwrapped_shape, unwrapped_num, storage, layout)


# overload declarations just to make linter happy
@overload
def local_view(
    local_allocated_buffers: tlx.buffered_tensor,
    buffer_idx: int,
    _semantic=None,
) -> tlx.buffered_tensor:
    ...


@overload
def local_view(
    local_allocated_buffers: tlx.mbarrier,
    buffer_idx: int,
    _semantic=None,
) -> tlx.mbarrier:
    ...


@overload
def local_view(
    local_allocated_buffers: tlx.clc_response,
    buffer_idx: int,
    _builder=None,
) -> tlx.clc_response:
    ...


@tl.builtin
def local_view(
    local_allocated_buffers: tlx.buffered_tensor | tlx.mbarrier | tlx.clc_response,
    buffer_idx: int,
    _semantic=None,
) -> tlx.buffered_tensor | tlx.mbarrier | tlx.clc_response:
    """
    Returns a subview of the buffer.
    """
    buffer_idx = _semantic._convert_elem_to_ir_value(buffer_idx, require_i64=False)
    view_handle = _semantic.builder.create_memdesc_subview(local_allocated_buffers.handle, buffer_idx)
    if isinstance(local_allocated_buffers, tlx.mbarrier):
        return tlx.mbarrier(view_handle, 0, local_allocated_buffers.type.layout,
                            is_warp_barrier=local_allocated_buffers.is_warp_barrier)
    elif isinstance(local_allocated_buffers, tlx.clc_response):
        return tlx.clc_response(view_handle, 0, local_allocated_buffers.type.layout)
    else:
        # Calculate the correct shape for the subview according to create_memdesc_subview logic
        original_shape = local_allocated_buffers.shape
        if local_allocated_buffers.type.num == 0:
            if len(original_shape) == 1:
                # For 1D tensors, subview creates a single element view with shape [1]
                new_shape = [1]
            else:
                # For multi-dimensional tensors, drop the first dimension
                new_shape = original_shape[1:]
        else:
            new_shape = original_shape

        return tlx.buffered_tensor(
            view_handle,
            local_allocated_buffers.type.scalar,
            new_shape,
            0,
            local_allocated_buffers.type.storage,
            local_allocated_buffers.type.layout,
        )


@tl.builtin
def _buffered_tensor_getitem(self, buffer_idx, _semantic=None):
    return local_view(self, buffer_idx, _semantic=_semantic)


def _get_remote_cta_rank_handle(remote_cta_rank, _semantic):
    """
    Convert remote_cta_rank to MLIR Value handle.

    Handles multiple input types:
    - tl.constexpr or int: Converted via _convert_elem_to_ir_value
    - tl.tensor: Extract .handle attribute
    """
    if isinstance(remote_cta_rank, tl.constexpr) or isinstance(remote_cta_rank, int):
        remote_cta_rank_handle = _semantic._convert_elem_to_ir_value(tl._unwrap_if_constexpr(remote_cta_rank),
                                                                     require_i64=False)
    else:
        assert isinstance(remote_cta_rank, tl.tensor), (
            f"`remote_cta_rank` is in type {type(remote_cta_rank)} (must be either `tl.tensor` or `tl.constexpr`)")
        remote_cta_rank_handle = remote_cta_rank.handle
    return remote_cta_rank_handle


@tl.builtin
def remote_view(
    local_allocated_buffer: tlx.mbarrier,
    remote_cta_rank: int | tl.constexpr | tl.tensor,
    _semantic=None,
) -> tlx.mbarrier:
    """
    Returns a remote view of the buffer. This returns a remote buf handle living in a CTA in the same CTA cluster with the
    executing CTA.
    :arg local_allocated_buffer: the local buffer handle we start with
    :arg remote_cta_rank: unique ID of the remote CTA within the CTA cluster. This ID is across all dims, so e.g. for
    a cluster of shape [2, 4] a valid unique ID could be 0~7, including the executing CTA itself
    :returns: a remote view of the buffer, located at the same relative location, but just in a possibly different CTA
    """
    assert isinstance(local_allocated_buffer, tlx.mbarrier), "remote_view only supports barrier for now"
    assert local_allocated_buffer.type.storage == storage_kind.smem, "remote_view requires local smem as input"
    remote_cta_rank_handle = _get_remote_cta_rank_handle(remote_cta_rank, _semantic)
    remote_buf_handle = _semantic.builder.create_map_to_remote_buffer(local_allocated_buffer.handle,
                                                                      remote_cta_rank_handle)
    if isinstance(local_allocated_buffer, tlx.mbarrier):
        return tlx.mbarrier(
            remote_buf_handle,
            0,
            local_allocated_buffer.type.layout,
            storage_kind.smemCluster,
        )
    else:
        raise ValueError("Unsupported type for local_allocated_buffer")


@tl.builtin
def remote_shmem_store(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    remote_cta_rank: int | tl.constexpr,
    _semantic=None,
) -> tl.tensor:
    """
    Store a distributed tensor into a buffer into the remote shared memory of a cluster.

    Uses PTX ``st.shared::cluster`` in the generic proxy. Before an async-proxy
    bulk copy reads these writes, establish cross-CTA synchronization and issue
    ``tlx.fence("async_shared_cluster")`` in the CTA performing the copy.
    """
    storage = dst.type.storage
    assert storage == tlx.storage_kind.smem, (
        "remote_shmem_store only supports local smem for dst. dst will be internally mapped to remote_cta_rank's shmem")
    assert remote_cta_rank is not None, "remote_cta_rank is required for remote_shmem_store"
    remote_cta_rank_handle = _get_remote_cta_rank_handle(remote_cta_rank, _semantic)
    return tl.tensor(
        _semantic.builder.create_remote_store(dst.handle, src.handle, remote_cta_rank_handle),
        tl.void,
    )


@tl.builtin
def async_remote_shmem_store(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    remote_cta_rank: int | tl.constexpr,
    barrier: tlx.mbarrier,
    store_reduce: str = "",
    _semantic=None,
) -> tl.tensor:
    """
    Asynchronously store or reduce a register tensor into cluster shared memory.
    The destination and completion mbarrier are mapped to remote_cta_rank,
    which may name the executing CTA itself.

    Reductions support matching int32/uint32 tensors on NVIDIA SM90+ with at
    least two physical CTAs in the cluster. "inc" and "dec" require uint32;
    each source element is a bound, not an increment/decrement amount.
    For old destination x and source bound b, "inc" writes 0 if x >= b,
    otherwise x + 1; "dec" writes b if x == 0 or x > b, otherwise x - 1.
    Each unique element completes four bytes on the mbarrier without an
    additional arrival.
    Both st.async and red.async use the generic proxy, not the async proxy.

    NOTE: this will increase the lifetime of
    the SMEM buffers involved to entire program, and potentially increase SMEM pressure.

    The regular store uses PTX ``st.async.shared::cluster.mbarrier::complete_tx::bytes``
    in the generic proxy. Asynchronous completion does not imply use of the async
    proxy. Waiting for the store's mbarrier does not replace a proxy fence before
    a subsequent async-proxy bulk copy reads the destination buffer.

    Args:
        dst: The destination buffer in local shared memory (will be internally mapped to remote CTA)
        src: The source tensor to store
        remote_cta_rank: The rank of the remote CTA within the cluster
        barrier: Local mbarrier mapped to the same CTA as dst for completion
        store_reduce: "" for a regular store (default), or "add", "min", "max",
            "and", "or", "xor", "inc", or "dec" for an integer reduction.
            MIN/MAX use the source dtype's signedness.
    """
    store_reduce = tl._unwrap_if_constexpr(store_reduce)
    reduce_kind_map = {
        "add": ir.DESCRIPTOR_REDUCE_KIND.ADD,
        "min": ir.DESCRIPTOR_REDUCE_KIND.MIN,
        "max": ir.DESCRIPTOR_REDUCE_KIND.MAX,
        "and": ir.DESCRIPTOR_REDUCE_KIND.AND,
        "or": ir.DESCRIPTOR_REDUCE_KIND.OR,
        "xor": ir.DESCRIPTOR_REDUCE_KIND.XOR,
        "inc": ir.DESCRIPTOR_REDUCE_KIND.INC,
        "dec": ir.DESCRIPTOR_REDUCE_KIND.DEC,
    }
    assert store_reduce == "" or store_reduce in reduce_kind_map, (
        f"store_reduce must be '', 'add', 'min', 'max', 'and', 'or', 'xor', 'inc', or 'dec', got {store_reduce!r}")
    reduce_kind = ir.DESCRIPTOR_REDUCE_KIND.NONE
    reduce_signed = False
    if store_reduce:
        options = _semantic.builder.options
        assert options.backend_name != "hip", "async remote reduction requires an NVIDIA backend"
        assert cuda_parse_arch(options.arch) >= 90, "async remote reduction requires NVIDIA SM90+"
        cluster_dims = options.ctas_per_cga or (options.num_ctas, 1, 1)
        assert cluster_dims[0] * cluster_dims[1] * cluster_dims[2] > 1, (
            "async remote reduction requires at least two physical CTAs in the cluster")
        assert isinstance(src, tl.tensor) and src.type.is_block(), "async remote reduction requires a register tensor"
        assert src.dtype in (tl.int32, tl.uint32), "async remote reduction supports only int32 or uint32"
        if store_reduce in ("inc", "dec"):
            assert src.dtype == tl.uint32, "async remote INC/DEC supports only uint32"
        assert src.dtype == dst.dtype, "async remote reduction source and destination types must match"
        assert _shape_as_ints(src.shape) == _shape_as_ints(
            dst.shape), ("async remote reduction source and destination shapes must match")
        assert isinstance(barrier, tlx.mbarrier) and barrier.type.storage == storage_kind.smem, (
            "async remote reduction requires a local shared-memory mbarrier")
        reduce_kind = reduce_kind_map[store_reduce]
        reduce_signed = src.dtype.is_int_signed()
    storage = dst.type.storage
    if storage == tlx.storage_kind.smemCluster:
        print("tlx.async_remote_shmem_store only supports smem dst, it internally calls mapa(dst)")
    assert storage == tlx.storage_kind.smem, (
        "async_remote_shmem_store only supports local smem for dst. dst will be internally mapped to remote_cta_rank's shmem"
    )
    assert remote_cta_rank is not None, "remote_cta_rank is required for async_remote_shmem_store"
    assert barrier is not None, "barrier is required for async_remote_shmem_store"
    remote_cta_rank_handle = _get_remote_cta_rank_handle(remote_cta_rank, _semantic)
    return tl.tensor(
        _semantic.builder.create_async_remote_store(dst.handle, src.handle, remote_cta_rank_handle, barrier.handle,
                                                    reduce_kind, reduce_signed),
        tl.void,
    )


@tl.builtin
def async_remote_shmem_copy(
    dst: tlx.buffered_tensor,
    src: tlx.buffered_tensor,
    remote_cta_rank: int | tl.constexpr,
    barrier: tlx.mbarrier,
    _semantic=None,
) -> tl.tensor:
    """
    Copy a local shared memory buffer to the remote shared memory of a cluster CTA.
    Notifies the remote CTA's mbarrier (via mapa) when the copy completes.

    NOTE: this will increase the lifetime of
    the SMEM buffers involved to entire program, and potentially increase SMEM pressure.

    Uses PTX: cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes

    This shared-memory bulk copy uses the async proxy, unlike the generic-proxy
    register store ``async_remote_shmem_store``. After generic-proxy writes to
    the source, establish completion and cross-CTA visibility as needed, then
    issue ``tlx.fence("async_shared_cluster")`` in the CTA performing this copy.

    Args:
        dst: The destination buffer in local shared memory (will be internally mapa'd to remote CTA)
        src: The source buffer in local shared memory
        remote_cta_rank: The rank of the remote CTA within the cluster
        barrier: mbarrier in local shared memory whose address will be mapa'd to the remote CTA
    """
    assert src.type.storage == tlx.storage_kind.smem, "async_remote_shmem_copy requires local smem src"
    assert dst.type.storage == tlx.storage_kind.smem, (
        "async_remote_shmem_copy requires local smem dst (will be mapa'd to remote CTA)")
    assert remote_cta_rank is not None, "remote_cta_rank is required for async_remote_shmem_copy"
    assert barrier is not None, "barrier is required for async_remote_shmem_copy"
    remote_cta_rank_handle = _get_remote_cta_rank_handle(remote_cta_rank, _semantic)
    return tl.tensor(
        _semantic.builder.create_async_remote_copy(src.handle, dst.handle, remote_cta_rank_handle, barrier.handle),
        tl.void,
    )


@tl.builtin
def _tensor_descriptor_ptr_getitem(self, index, _semantic=None):
    """
    Index into the tensor descriptor pointer array.
    Returns a pointer to the descriptor at the given index.
    Advances by descriptor_size bytes per index.

    :param index: The index into the descriptor array (can be int, constexpr, or tensor)
    :return: A new tensor_descriptor_ptr pointing to the indexed descriptor
    """
    descriptor_size = self.descriptor_size

    # Convert index to IR value
    if isinstance(index, tl.tensor):
        # If it's a tensor, use its handle directly
        index_handle = index.handle
    elif isinstance(index, int) or isinstance(index, tl.constexpr):
        index_val = tl._unwrap_if_constexpr(index)
        index_handle = _semantic.builder.get_int32(index_val)
    else:
        raise TypeError(f"Index must be int, constexpr, or tensor, got {type(index)}")

    # Multiply index by descriptor_size to get byte offset
    size_handle = _semantic.builder.get_int32(descriptor_size)
    offset_handle = _semantic.builder.create_mul(index_handle, size_handle)

    # Create addptr to advance by index * descriptor_size bytes
    indexed_handle = _semantic.builder.create_addptr(self.handle, offset_handle)

    # Return a new tensor_descriptor_ptr, preserving the original num and descriptor_size
    # This allows proper bounds tracking across the entire array
    return tlx.tensor_descriptor_ptr(indexed_handle, self.num, descriptor_size)


tlx.buffered_tensor.__getitem__ = _buffered_tensor_getitem
tlx.mbarrier.__getitem__ = _buffered_tensor_getitem
tlx.clc_response.__getitem__ = _buffered_tensor_getitem
tlx.tensor_descriptor_ptr.__getitem__ = _tensor_descriptor_ptr_getitem


@tl.builtin
def subslice(
    local_allocated_buffer: tlx.buffered_tensor,
    offset: int,
    size: int,
    dim: int = -1,
    _semantic=None,
) -> tlx.buffered_tensor:
    """
    Returns a subslice of the buffer (in TMEM). The source has to be 128xN or 64xN. The slicing is
    along the innermost dimension by default; dim=0 slices the rows (TMEM lanes) of a 2D buffer.

    A row slice is how a task of fewer than 4 warps addresses TMEM: warp w of a warpgroup can only
    access lanes [32 * (w % 4), 32 * (w % 4) + 32), so such a task may only load or store the rows
    held in the lanes of its own warps (for example, a 2-warp task starting at warp 4k + 2 owns rows
    64-127 of a 128xN buffer, or rows 32-63 of a 64xN buffer). Warp i of the task accesses the
    rows of lane quadrant i of the slice; pin the task with `warp_group_start_id` so that this is
    its own quadrant, and pass the register layout to `local_load` or `local_store` explicitly (`layout=`).

    :param local_allocated_buffer: the source buffer
    :param offset: the start offset of the subslice, in terms of number of elements
    :param size: the size of the subslice, in terms of number of elements
    :param dim: the sliced dimension: -1 (innermost, default) or 0 (rows of a 2D buffer)
    """
    # this is for TMEM subslice
    dim = tl._unwrap_if_constexpr(dim)
    offset = tl._unwrap_if_constexpr(offset)
    size = tl._unwrap_if_constexpr(size)
    assert local_allocated_buffer.type.storage == tlx.storage_kind.tmem, "subslice is only supported for tmem"
    assert isinstance(local_allocated_buffer.type, tl.block_type), "subslice src is not block type"
    shape = list(local_allocated_buffer.type.shape)
    assert dim in (-1, len(shape) - 1) or (dim == 0 and len(shape) == 2), "subslice dim must be -1 or 0 (2D rows)"
    subslice_shape = shape[:-1] + [size] if dim in (-1, len(shape) - 1) else [size] + shape[1:]
    return tlx.buffered_tensor(
        _semantic.builder.create_tmem_subslice(local_allocated_buffer.handle, offset, size, dim),
        local_allocated_buffer.type.element_ty,
        subslice_shape,
        local_allocated_buffer.type.num,
        local_allocated_buffer.type.storage,
        local_allocated_buffer.type.layout,
    )


@tl.builtin
def local_slice(
    buffer: tlx.buffered_tensor,
    offset: list[int | tl.tensor],
    shape: list[int],
    _semantic=None,
) -> tlx.buffered_tensor:
    """Return a same-rank local-memory subview.

    SMEM offsets may be integers, constexprs, or runtime scalar i32 tensors.
    When any offset is runtime-valued, the dynamic subslice IR operation is
    used. Runtime offsets must keep the view within the source allocation and
    satisfy the same tile-alignment contract as static offsets; violating
    either condition is undefined behavior.
    """
    has_runtime_offset = any(isinstance(value, tl.tensor) for value in offset)
    if buffer.type.storage == tlx.storage_kind.tmem:
        # TMEM can only slice along the innermost dimension
        assert not has_runtime_offset, "runtime local_slice offsets are only supported for SMEM"
        assert len(offset) == 2 and len(shape) == 2
        assert offset[0] == 0
        assert shape[0] == buffer.type.shape[0]
        return subslice(buffer, offset[1], shape[1], _semantic=_semantic)

    if has_runtime_offset:
        assert buffer.type.storage == tlx.storage_kind.smem, "runtime local_slice offsets are only supported for SMEM"
        unwrapped_shape = [tl._unwrap_if_constexpr(dim) for dim in shape]
        assert len(offset) == len(
            buffer.type.shape) == len(unwrapped_shape), "local_slice offset and shape must match the source rank"
        offset_handles = [_semantic._convert_elem_to_ir_value(value, require_i64=False) for value in offset]
        slice_handle = _semantic.builder.create_memdesc_dynamic_subslice(buffer.handle, offset_handles, unwrapped_shape)
        shape = unwrapped_shape
    else:
        slice_handle = _semantic.builder.create_memdesc_subslice(buffer.handle, offset, shape)

    return tlx.buffered_tensor(
        slice_handle,
        buffer.type.scalar,
        shape,
        0,
        buffer.type.storage,
        buffer.type.layout,
    )


@tl.builtin
def async_load(
    src: tl.tensor,
    result: tlx.buffered_tensor,
    mask: Optional[tl.tensor] = None,
    other: Optional[tl.tensor] = None,
    cache_modifier: str = "",
    eviction_policy: str = "",
    is_volatile: bool = False,
    bulk: bool = False,
    bulk_size: Optional = None,
    barrier: tlx.mbarrier = None,
    _semantic=None,
) -> tlx.async_token:
    """
    Loads buffer from global to local memory asynchronously.

    When ``mask`` is provided and ``other`` is omitted, masked destination
    elements are filled with zero.

    When ``bulk=True``, emits a single ``cp.async.bulk`` instruction instead of
    per-thread ``cp.async`` copies. Requirements for bulk mode:

    - ``result`` must be 1-D
    - ``barrier`` (an ``mbarrier``) is required for completion tracking
    - ``mask`` and ``other`` must not be set
    - ``bulk_size`` specifies the number of bytes to copy; if omitted it is
      computed from the result buffer shape and element type
    """
    bulk = tl._unwrap_if_constexpr(bulk)

    if bulk:
        assert len(result.type.shape) == 1, "bulk async_load requires a 1D result buffer"
        assert barrier is not None, "bulk async_load requires a barrier"
        assert mask is None, "bulk async_load does not support mask"
        assert other is None, "bulk async_load does not support other"

        # Compute destination buffer size in bytes
        dest_bytes = result.type.shape[0] * (result.type.element_ty.primitive_bitwidth // 8)

        # Compute bulk_size if not provided
        if bulk_size is None:
            bulk_size = dest_bytes

        # Validate constant bulk_size does not exceed the destination buffer
        const_bulk_size = None
        if isinstance(bulk_size, tl.constexpr):
            const_bulk_size = bulk_size.value
        elif not isinstance(bulk_size, tl.tensor):
            const_bulk_size = int(bulk_size)
        if const_bulk_size is not None:
            assert const_bulk_size <= dest_bytes, (
                f"bulk_size ({const_bulk_size}) exceeds destination buffer size ({dest_bytes} bytes)")

        # Convert bulk_size to an i32 IR value
        if isinstance(bulk_size, tl.constexpr):
            bulk_size_handle = _semantic.builder.get_int32(bulk_size.value)
        elif isinstance(bulk_size, tl.tensor):
            bulk_size_handle = bulk_size.handle
        else:
            bulk_size_handle = _semantic.builder.get_int32(int(bulk_size))

        cache = _semantic._str_to_load_cache_modifier(cache_modifier)
        eviction = _semantic._str_to_eviction_policy(eviction_policy)
        return tlx.async_token(
            _semantic.builder.create_async_load(
                src.handle,
                result.handle,
                None,
                None,
                cache,
                eviction,
                is_volatile,
                bulk_size_handle,
                barrier.handle,
                True,
            ))

    assert bulk_size is None, "bulk_size requires bulk=True"
    assert barrier is None, "barrier requires bulk=True"

    # Unwrap constexpr, apply the TLX zero-fill default, and convert to tensor.
    mask = tl._unwrap_if_constexpr(mask)
    other = tl._unwrap_if_constexpr(other)
    if mask is not None and other is None:
        other = 0.0
    if mask is not None:
        mask = _semantic.to_tensor(mask)
    if other is not None:
        other = _semantic.to_tensor(other)

    if src.type.is_ptr() and src.type.element_ty.is_block():
        # Load by a block pointer: `pointer_type<block_type<>>`
        # unsupported for now
        raise NotImplementedError("async_load by block pointer is not supported yet")
    else:
        # Load by a tensor of pointers or a pointer of scalar: `block_type<pointer_type<>>` or `pointer_type<>`
        _, src, mask, other, _ = _semantic._prepare_load(src, mask, other)

    cache = _semantic._str_to_load_cache_modifier(cache_modifier)
    eviction = _semantic._str_to_eviction_policy(eviction_policy)
    return tlx.async_token(
        _semantic.builder.create_async_load(
            src.handle,
            result.handle,
            mask.handle if mask else None,
            other.handle if other else None,
            cache,
            eviction,
            is_volatile,
            None,
            None,
            False,
        ))


@tl.builtin
def async_load_commit_group(
    tokens: list[tlx.async_token] = [],
    _semantic=None,
) -> tlx.async_token:
    """
    Commits all prior initiated but uncommitted async_load ops an async group.
    Each token represents a tracked async load operation.
    """
    handles = [t.handle for t in tokens]
    return tlx.async_token(_semantic.builder.create_async_commit_group(handles))


@tl.builtin
def async_load_wait_group(
    pendings: tl.constexpr,
    tokens: list[tlx.async_token] = [],
    _semantic=None,
) -> tlx.async_token:
    """
    Wait for completion of prior asynchronous copy operations.
    Each token represents a tracked async commit group operation.
    """
    pendings = tl._unwrap_if_constexpr(pendings)
    handles = [t.handle for t in tokens]
    return tlx.async_token(_semantic.builder.create_async_wait(handles, pendings))


@tl.builtin
def local_load(
    src: tlx.buffered_tensor,
    token: tlx.async_token = None,
    layout=None,
    relaxed: bool = False,
    rematerialize_coordinates: tl.constexpr = False,
    rematerialize_coordinates_group: tl.constexpr = None,
    _semantic=None,
    *,
    tmem_no_sink: tl.constexpr = False,
) -> tl.tensor:
    """
    Loads buffer from local or tensor memory into a distributed tensor.

    ``token`` (optional) carries an explicit async-wait dependency to the load.

    ``layout`` (optional) pins the register layout of the loaded value, written
    as a ``tlx.layout(...)`` (Shape:Stride). It is mapped to a ``#linear``
    encoding so the compiler propagates it back and avoids ``convert_layout``.

    ``relaxed=False`` does not infer or insert an async wait. Without a
    ``token``, AMD lowering retains conservative producer-to-consumer
    dependency and wait-count tracking. The caller must issue an async wait
    before consuming a tile produced by asynchronous copies.

    ``relaxed=True`` tells AMD lowering that a preceding async wait already
    orders the LDS load after its async producer, avoiding a redundant
    producer-to-consumer dependency and wait count when no ``token`` is
    threaded to the load. Membar analysis materializes the workgroup barrier
    required after the memory-wait operation. This marker does not release the
    tile for a later refill: reusing the same LDS slice still requires the
    consumer-to-refill workgroup barrier inferred by membar analysis.

    ``rematerialize_coordinates=True`` starts fresh lane/warp address live
    ranges at this load. This can avoid keeping a cheap LDS address live
    through a register-heavy region.

    ``rematerialize_coordinates_group=N`` shares one fresh coordinate anchor
    among local loads with the same integer group in a basic block. Use it for
    adjacent independent loads that should reuse address arithmetic without
    extending the coordinate lifetime outside that region.

    ``tmem_no_sink=True`` keeps this Blackwell tensor-memory load at its
    current position during TMEM interleaving. Use it to issue a load early
    when overlapping its latency outweighs extending the value's live range.
    """
    block_type = tl.block_type(src.type.element_ty, src.type.shape)
    storage = src.type.storage
    layout = tl._unwrap_if_constexpr(layout)
    relaxed = tl._unwrap_if_constexpr(relaxed)
    assert isinstance(relaxed, bool), f"relaxed must be a constexpr bool, got {type(relaxed).__name__}"
    rematerialize_coordinates = tl._unwrap_if_constexpr(rematerialize_coordinates)
    rematerialize_coordinates_group = tl._unwrap_if_constexpr(rematerialize_coordinates_group)
    assert isinstance(rematerialize_coordinates, bool), ("rematerialize_coordinates must be a constexpr bool, got "
                                                         f"{type(rematerialize_coordinates).__name__}")
    assert (rematerialize_coordinates_group is None
            or (isinstance(rematerialize_coordinates_group, int)
                and not isinstance(rematerialize_coordinates_group, bool) and rematerialize_coordinates_group
                >= 0)), "rematerialize_coordinates_group must be a non-negative constexpr int or None"
    assert not (rematerialize_coordinates and rematerialize_coordinates_group is not None), (
        "rematerialize_coordinates and rematerialize_coordinates_group "
        "are mutually exclusive")
    tmem_no_sink = tl._unwrap_if_constexpr(tmem_no_sink)
    assert isinstance(tmem_no_sink, bool), "tmem_no_sink must be a constexpr bool"
    assert not tmem_no_sink or storage == tlx.storage_kind.tmem, "tmem_no_sink requires a tensor-memory load"
    if storage == tlx.storage_kind.tmem:
        _assert_blackwell_for_tmem(_semantic.builder.options.arch)
        if layout is not None:
            # Pin the load result to the requested register layout directly, and
            # mark it as a user layout so later TMEM-layout optimization treats
            # it as a hard anchor instead of rewriting it to a preferred layout.
            enc = layout.to_ir(_semantic.builder, src.type.shape, src.type.element_ty)
            load_handle = _semantic.builder.create_tmem_load(src.handle, enc, token.handle if token else None,
                                                             userLayout=True, noSink=tmem_no_sink)
            return tl.tensor(load_handle, block_type)
        tmem_compatible_layout_encoding = _create_tmem_compatible_tensor_layout_encoding(_semantic.builder, src)
        load_handle = _semantic.builder.create_tmem_load(src.handle, tmem_compatible_layout_encoding,
                                                         token.handle if token else None, noSink=tmem_no_sink)
        output = _semantic.builder.create_release_layout(load_handle, relaxed=True)
        return tl.tensor(output, block_type)
    else:
        is_hip = _semantic.builder.options.backend_name == "hip"
        synced_via_async_wait = (token is not None or relaxed) and is_hip
        rematerialize_coordinates = rematerialize_coordinates and is_hip
        rematerialize_coordinates_group = rematerialize_coordinates_group if is_hip else None
        if layout is not None:
            # Pin the load result to the requested register layout, wrapped as a
            # user layout so remove-layout-conversions anchors it (won't rewrite
            # it to a "preferred" layout). Unlike require_layout, this survives
            # even when the only consumer is layout-flexible.
            enc = layout.to_ir(_semantic.builder, src.type.shape, src.type.element_ty)
            output = _semantic.builder.create_local_load(
                src.handle,
                token.handle if token else None,
                layoutEncoding=enc,
                syncedViaAsyncWait=synced_via_async_wait,
                rematerializeCoordinates=rematerialize_coordinates,
                rematerializeCoordinatesGroup=rematerialize_coordinates_group,
            )
        else:
            output = _semantic.builder.create_local_load(
                src.handle,
                token.handle if token else None,
                syncedViaAsyncWait=synced_via_async_wait,
                rematerializeCoordinates=rematerialize_coordinates,
                rematerializeCoordinatesGroup=rematerialize_coordinates_group,
            )
        return tl.tensor(output, block_type)


@tl.builtin
def local_gather(
    src: tlx.buffered_tensor,
    indices: tlx.buffered_tensor,
    axis: int,
    token: tlx.async_token = None,
    _semantic=None,
) -> tl.tensor:
    """
    gather elements from shared memory along a specified axis using an indices tensor.
    """
    block_type = tl.block_type(src.type.element_ty, indices.type.shape)
    storage = src.type.storage
    assert storage == tlx.storage_kind.smem, "local_gather only supports shared memory!"
    output = _semantic.builder.create_local_gather(src.handle, indices.handle, axis)
    return tl.tensor(output, block_type)


@tl.builtin
def local_scatter(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    indices: tlx.buffered_tensor,
    axis: int,
    token: tlx.async_token = None,
    _semantic=None,
) -> tl.tensor:
    """
    Scatter elements to shared memory along a specified axis using an indices tensor.
    """
    storage = dst.type.storage
    assert storage == tlx.storage_kind.smem, "local_scatter only supports shared memory!"
    return tl.tensor(_semantic.builder.create_local_scatter(dst.handle, src.handle, indices.handle, axis), tl.void)


@tl.builtin
def local_store(
    dst: tlx.buffered_tensor,
    src: tl.tensor,
    layout=None,
    _semantic=None,
) -> tl.tensor:
    """
    Store a distributed tensor into a buffer in local or tensor memory.

    ``layout`` (optional, tensor memory only) pins the register layout the value
    is stored from, written as a ``tlx.layout(...)`` (Shape:Stride) as for
    ``local_load``. A task of 1 or 2 warps storing into a row slice must pass it.
    """
    storage = dst.type.storage
    layout = tl._unwrap_if_constexpr(layout)
    if storage == tlx.storage_kind.tmem:
        _assert_blackwell_for_tmem(_semantic.builder.options.arch)
        if layout is not None:
            enc = layout.to_ir(_semantic.builder, dst.type.shape, dst.type.element_ty)
            src_handle = _semantic.builder.create_require_layout(src.handle, enc, pin=True)
        else:
            tmem_compatible_layout_encoding = _create_tmem_compatible_tensor_layout_encoding(_semantic.builder, dst)
            src_handle = _semantic.builder.create_require_layout(src.handle, tmem_compatible_layout_encoding)
        return tl.tensor(_semantic.builder.create_tmem_store(dst.handle, src_handle), tl.void)

    assert layout is None, "local_store only takes a layout for tensor memory"
    return tl.tensor(_semantic.builder.create_local_store(dst.handle, src.handle), tl.void)


@tl.builtin
def assert_same_layout(
    lhs,
    rhs,
    _semantic=None,
) -> None:
    """Statically assert that two final layouts are equivalent.

    ``rhs`` may be another register/buffer value or a constant TLX layout. The
    comparison runs after TTGIR layout propagation and compares LinearLayouts.
    """
    rhs = tl._unwrap_if_constexpr(rhs)
    if isinstance(rhs, (tl.tensor, tlx.buffered_tensor)):
        _semantic.builder.create_assert_same_layout(lhs.handle, rhs.handle)
        return
    if not isinstance(rhs, tlx.layout_encoding):
        raise TypeError("`rhs` must be a TLX tensor/buffer value or layout encoding")
    if isinstance(rhs, tlx.layout):
        expected_encoding = rhs.to_ir(_semantic.builder, lhs.type.shape, lhs.type.element_ty)
    else:
        expected_encoding = rhs.to_ir(_semantic.builder)
    _semantic.builder.create_assert_same_layout_expected(lhs.handle, expected_encoding)


@tl.builtin
def dump_layout(
    x,
    _semantic=None,
) -> None:
    """
    Compile-time diagnostic that prints the resolved layout of a value.

    ``x`` may be a register tensor (``tl.tensor``) or a shared/tensor-memory
    buffer (``tlx.buffered_tensor``). The value's type, encoding, and expanded
    linear layout are printed to the compiler log during compilation; no device
    code is emitted and nothing is returned.

    The layout is rendered in CuTe ``Shape:Stride`` notation and maps a
    coordinate to the *logical* tensor's row-major element index (its codomain):
    for a register tensor a ``(thread, value)`` coordinate -> the logical
    element index it holds, and for a buffer an offset -> the buffer element
    index. Strides are offsets in that logical index space, not physical
    byte/bank addresses.

    This is a static host-side diagnostic and is distinct from the runtime,
    device-side ``tl.device_print`` / ``tl.print``.
    """
    _semantic.builder.create_dump_layout(x.handle)


def _shape_as_ints(shape):
    return [int(tl._unwrap_if_constexpr(dim)) for dim in shape]


_SCALE_TMEM_COPY_DTYPES = (tl.int8, tl.uint8, tl.float8e8m0fnu)


def _is_scale_tmem_copy_candidate(dst: tlx.buffered_tensor) -> bool:
    if dst.type.storage != tlx.storage_kind.tmem:
        return False
    if dst.type.scalar not in _SCALE_TMEM_COPY_DTYPES:
        return False
    return isinstance(dst.type.layout, (tlx.DummyTMEMLayoutEncoding, tlx.tensor_memory_scales_layout_encoding))


def _verify_scale_tmem_copy_shape(src: tlx.buffered_tensor, dst: tlx.buffered_tensor) -> None:
    src_shape = _shape_as_ints(src.type.shape)
    dst_shape = _shape_as_ints(dst.type.shape)
    error_msg = ("scale tmem_copy requires an explicit packed i8 SMEM shape matching the rank-2 TMEM scale shape; "
                 "accepted source shapes are [rows / 128, cols / 4, 32, 16], "
                 "[rows / 128, cols / 4, 32, 4, 4], [1, rows / 128, cols / 4, 2, 256], "
                 "[rows / 128, (cols / 4) * 512], or [32 * num_blocks, 16] for a "
                 "[128, 16 * num_blocks] destination")

    assert src.type.scalar in _SCALE_TMEM_COPY_DTYPES and dst.type.scalar in _SCALE_TMEM_COPY_DTYPES, error_msg
    assert len(dst_shape) == 2, error_msg

    rows, cols = dst_shape
    assert rows % 128 == 0 and cols % 4 == 0, error_msg

    rep_rows = rows // 128
    rep_cols = cols // 4
    accepted_shapes = [
        [rep_rows, rep_cols, 32, 16],
        [rep_rows, rep_cols, 32, 4, 4],
        [1, rep_rows, rep_cols, 2, 256],
        [rep_rows, rep_cols * 512],
    ]
    if rows == 128 and cols % 16 == 0:
        accepted_shapes.append([32 * (cols // 16), 16])
    # 2CTA scaled MMA stages the full-N B scales into per-CTA 128-row TMEM, so
    # the 5D blocked source may split the same block count differently across
    # its rep axes; the copy lowering derives the reps from the source shape.
    if (len(src_shape) == 5 and src_shape[0] == 1 and src_shape[3:] == [2, 256]
            and src_shape[1] * src_shape[2] == rep_rows * rep_cols):
        return
    assert src_shape in accepted_shapes, error_msg


@tl.builtin
def tmem_copy(
    src: tlx.buffered_tensor,
    dst: tlx.buffered_tensor,
    _semantic=None,
) -> None:
    """
    Start an asynchronous copy from shared memory to tensor memory.

    This maps directly to NVIDIA Blackwell's tcgen05.cp instruction,
    enabling efficient data movement from SMEM to TMEM without going
    through registers.

    Args:
        src: Source buffer in shared memory (SMEM).
        dst: Destination buffer in tensor memory (TMEM).

    Note:
        The current semantics of the instruction are not well defined and
        the API may change in the future. Use at your own risk.
    """
    assert isinstance(src, tlx.buffered_tensor), "source must be a buffered tensor"
    assert isinstance(dst, tlx.buffered_tensor), "destination must be a buffered tensor"
    assert src.type.storage == tlx.storage_kind.smem, "source must be in shared memory"
    assert dst.type.storage == tlx.storage_kind.tmem, "destination must be in tensor memory"
    _assert_blackwell_for_tmem(_semantic.builder.options.arch)
    if _is_scale_tmem_copy_candidate(dst):
        _verify_scale_tmem_copy_shape(src, dst)
    _semantic.builder.create_tmem_copy(src.handle, dst.handle)


@tl.builtin
def tmem_shift(buffer: tlx.buffered_tensor, _semantic=None) -> None:
    """Shift every row of a tensor-memory buffer down by one row.

    The operation is asynchronous and maps to one ``tcgen05.shift.down``
    instruction per 32-byte row segment. Within each 32-row TMEM group, rows
    0 through 30 receive the previous contents of the following row and row 31
    is unchanged.

    Call :func:`tcgen05_commit` with an mbarrier and wait on that barrier before
    consuming the shifted buffer.

    Args:
        buffer: Mutable rank-2 tensor-memory buffer to shift in place.
    """
    assert isinstance(buffer, tlx.buffered_tensor), "buffer must be a buffered tensor"
    assert buffer.type.storage == tlx.storage_kind.tmem, "buffer must be in tensor memory"
    assert len(buffer.type.shape) == 2, "buffer must be rank 2"
    _assert_blackwell_for_tmem(_semantic.builder.options.arch)
    _semantic.builder.create_tmem_shift(buffer.handle)


@tl.builtin
def local_trans(input: tlx.buffered_tensor, dims: Tuple[int] = (1, 0), _semantic=None) -> tlx.buffered_tensor:
    """
    Permutes the dimensions of a tensor.

    If the parameter :code:`dims` is not specified, the function defaults to a (1,0) permutation,
    effectively transposing a 2D tensor.

    :param input: The input tensor.
    :param dims: The desired ordering of dimensions.  For example,
        :code:`(2, 1, 0)` reverses the order dims in a 3D tensor.
    """
    if len(input.type.shape) != len(dims):
        raise ValueError("permute dims must have the same length as input shape")
    if sorted(tl._unwrap_if_constexpr(d) for d in dims) != list(range(len(dims))):
        raise ValueError(f"permute dims must be a permutation of 0, 1, ..., n-1, but were {dims}")

    permuted_handle = _semantic.builder.create_memdesc_trans(input.handle, dims)
    return input.make_permute(permuted_handle, dims)


@tl.builtin
def local_reshape(
    src: tlx.buffered_tensor,
    shape: list[tl.constexpr],
    _semantic=None,
) -> tlx.buffered_tensor:
    """
    Reshape a shared-memory descriptor without moving data.
    """
    assert isinstance(src, tlx.buffered_tensor) and src.type.storage == tlx.storage_kind.smem, (
        "TLX local_reshape only supports SMEM")
    reshape_handle = _semantic.builder.create_memdesc_reshape(src.handle, shape)
    layout = tlx.layout(tlx.swizzled_layout.make_default(rank=len(shape)))
    return tlx.buffered_tensor(
        reshape_handle,
        src.type.scalar,
        shape,
        src.type.num,
        src.type.storage,
        layout,
    )


@tl.builtin
def local_reinterpret(
    src: tlx.buffered_tensor,
    dtype: tl.dtype,
    shape: list[tl.constexpr] = None,
    layout: tl.constexpr = None,
    pin: tl.constexpr = True,
    _semantic=None,
) -> tlx.buffered_tensor:
    """
    Reinterpret the dtype and shape of a buffered tensor.

    When ``layout`` is supplied, the descriptor is also viewed through that
    explicit memory layout. Shared-memory layouts support the Gluon CDNA4
    transpose-read path. Tensor memory additionally supports the scales layout
    for byte transport into typed scaled-MMA operands. With ``pin=False``, an
    SMEM view remains optimizer-flexible instead of becoming a hard
    ``#tlx.user_layout`` anchor. Without ``layout`` the source layout is
    preserved for compatibility.
    """
    layout = tl._unwrap_if_constexpr(layout)
    pin = tl._unwrap_if_constexpr(pin)
    assert isinstance(pin, bool), f"pin must be a constexpr bool, got {type(pin).__name__}"
    if shape is None:
        shape = src.type.shape
    else:
        assert isinstance(src, tlx.buffered_tensor) and src.type.storage == tlx.storage_kind.smem, (
            "TLX local_reinterpret with reshaping only supports SMEM")

    encoding = None
    if layout is not None:
        assert isinstance(src, tlx.buffered_tensor)
        is_smem_layout = src.type.storage == tlx.storage_kind.smem and isinstance(layout, tlx.shared_layout_encoding)
        is_tmem_scales_layout = (src.type.storage == tlx.storage_kind.tmem
                                 and isinstance(layout, tlx.tensor_memory_scales_layout_encoding))
        assert is_smem_layout or is_tmem_scales_layout, (
            "TLX local_reinterpret only supports explicit shared-memory layouts "
            "or the tensor-memory scales layout")
        encoding = layout.to_ir(_semantic.builder)
        # Match local_alloc's explicit-layout contract for SMEM. TMEM scales
        # already use a concrete hardware encoding and need no user wrapper.
        if is_smem_layout and pin and not getattr(layout, "_tlx_default", False):
            layout = copy.copy(layout)
            layout._tlx_user_pinned = True
            encoding = _semantic.builder.make_user_layout_attr(encoding)
    reinterpreted_value_handle = _semantic.builder.create_memdesc_reinterpret(src.handle,
                                                                              dtype.to_ir(_semantic.builder), shape,
                                                                              encoding)
    result_layout = layout if layout is not None else src.type.layout
    return tlx.buffered_tensor(
        reinterpreted_value_handle,
        dtype,
        shape,
        src.type.num,
        src.type.storage,
        result_layout,
    )


@tl.builtin
def async_descriptor_load(
    desc: tl.tensor_descriptor_base,
    result: tlx.buffered_tensor,
    offsets: list[tl.tensor],
    barrier: tlx.mbarrier,
    pred: tl.tensor = None,
    cache_modifier: str = "",
    eviction_policy: str = "",
    multicast_targets: list[tl.tensor] = [],
    two_ctas: bool = False,
    _semantic=None,
) -> None:
    """
    Async TMA load from global memory to shared memory, tracked by a barrier.

    Args:
        desc: TMA tensor descriptor.
        result: Destination buffered tensor in SMEM.
        offsets: Coordinates in the global tensor.
        barrier: The mbarrier to signal upon TMA completion.
        pred: Optional predicate for conditional load.
        cache_modifier: Cache modifier hint.
        eviction_policy: L2 eviction policy.
        multicast_targets: List of CTA indices for multicast TMA.
        two_ctas: If True, uses .cta_group::2 on the TMA instruction and
                 automatically applies remote_view to map the barrier to the
                 leader CTA (rank 0) via mapa.shared::cluster. The .cta_group::2
                 modifier routes the mbarrier completion signal based on the
                 %cluster_ctarank parity of the barrier address. Together with
                 the remote_view to rank 0 (even parity), this ensures both CTAs'
                 TMA loads signal the leader's barrier.
    """
    assert isinstance(desc, tl.tensor_descriptor_base)
    arch = _semantic.builder.options.arch
    if isinstance(arch, str) and arch.startswith("gfx"):
        raise NotImplementedError(f"tlx.async_descriptor_load is NV-only; got AMD arch '{arch}'. "
                                  "Use tlx.async_amd_descriptor_load on TDM-capable AMD targets (gfx1250+).")
    assert eviction_policy in ("", "evict_first", "evict_last"), (
        f"eviction_policy must be '', 'evict_first', or 'evict_last', got '{eviction_policy}'")
    ndim = len(desc.block_shape)
    assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"
    # 1D TMA doesn't use swizzling, so request unswizzled NVMMASharedEncoding. An explicitly unswizzled NVMMA
    # destination is kept as is.
    layout = result.type.layout
    swizzled = ndim > 1 and not (isinstance(layout, tlx.nv_mma_shared_layout_encoding) and not layout.swizzled)
    result_handle = require_nv_mma_shared_layout(result, swizzled, _semantic.builder)
    multicast_targets = _semantic._convert_to_ir_values(multicast_targets, require_i64=False)
    offsets = _semantic._convert_to_ir_values(offsets, require_i64=False)
    cache = _semantic._str_to_load_cache_modifier(cache_modifier)
    eviction = _semantic._str_to_eviction_policy(eviction_policy)
    if pred is None:
        pred_handle = _semantic.builder.get_int1(True)
    else:
        pred_handle = pred.handle
    if two_ctas:
        # Both CTAs signal the leader's barrier via .cta_group::2.
        # Round cta_rank down to even to get the leader of the CTA pair.
        cta_rank = tl.tensor(_semantic.builder.create_cluster_cta_rank(), tl.int32)
        leader_rank = cta_rank.__and__(~1, _semantic=_semantic)
        barrier = remote_view(barrier, leader_rank, _semantic=_semantic)
    _semantic.builder.create_async_TMA_load(
        multicast_targets,
        desc.handle,
        offsets,
        barrier.handle,
        pred_handle,
        result_handle,
        cache,
        eviction,
        False,
        bool(two_ctas),
    )


@tl.builtin
def async_descriptor_gather(
    desc: tl.tensor_descriptor_base,
    result: tlx.buffered_tensor,
    x_offsets: tl.tensor,
    y_offset: tl.tensor,
    barrier: tlx.mbarrier,
    pred: tl.tensor = None,
    multicast: bool = False,
    _semantic=None,
) -> None:
    """Asynchronously gather rows from global memory into shared memory.

    ``desc`` must describe a 2D tensor with a one-row block. ``x_offsets``
    selects the source row for each row of ``result``, while ``y_offset`` is
    the common column offset. The TMA transaction signals ``barrier`` when all
    bytes have arrived.
    """
    assert isinstance(desc, tl.tensor_descriptor_base), "desc must be a tensor descriptor"
    arch = _semantic.builder.options.arch
    try:
        capability = int(cuda_parse_arch(arch))
    except (TypeError, ValueError):
        raise NotImplementedError(
            f"tlx.async_descriptor_gather is only available on Blackwell; got arch {arch!r}") from None
    if capability < 100:
        raise NotImplementedError(f"tlx.async_descriptor_gather is only available on Blackwell; got arch {arch!r}")

    assert isinstance(result, tlx.buffered_tensor) and result.type.storage == tlx.storage_kind.smem, (
        "result must be a buffered tensor in SMEM")
    assert isinstance(barrier, tlx.mbarrier), "barrier must be an mbarrier"
    assert len(desc.block_shape) == 2, f"descriptor must be 2D, but got block shape {desc.block_shape}"
    assert int(desc.block_shape[0]) == 1, f"descriptor block must have 1 row, but got {desc.block_shape}"

    assert isinstance(x_offsets, tl.tensor) and x_offsets.type.is_block(), "x_offsets must be a tensor"
    assert len(x_offsets.shape) == 1, f"x_offsets must be 1D, but got shape {x_offsets.shape}"
    assert x_offsets.dtype in (tl.int16,
                               tl.int32), (f"x_offsets must have dtype int16 or int32, but got {x_offsets.dtype}")

    result_shape = [int(tl._unwrap_if_constexpr(dim)) for dim in result.shape]
    block_shape = [int(tl._unwrap_if_constexpr(dim)) for dim in desc.block_shape]
    num_rows = int(tl._unwrap_if_constexpr(x_offsets.shape[0]))
    assert result_shape == [num_rows, block_shape[1]
                            ], (f"result shape must be [{num_rows}, {block_shape[1]}], but got {result_shape}")
    assert result.dtype == desc.dtype, f"result dtype must match descriptor dtype {desc.dtype}, but got {result.dtype}"
    assert num_rows >= 8, f"descriptor gather must have at least 8 rows, but got {num_rows}"
    assert num_rows % 4 == 0, f"descriptor gather row count must be a multiple of 4, but got {num_rows}"
    assert result.dtype.primitive_bitwidth <= 32, (
        f"descriptor gather dtype cannot be greater than 32 bits, but got {result.dtype}")
    min_cols = 32 // result.dtype.primitive_bitwidth * 8
    assert block_shape[1] >= min_cols, (
        f"descriptor gather of {result.dtype} must have at least {min_cols} columns, but got {block_shape[1]}")

    if x_offsets.dtype == tl.int16:
        x_offsets = _semantic.cast(x_offsets, tl.int32)
    y_offset = _semantic.to_tensor(y_offset)
    assert not y_offset.type.is_block() and y_offset.dtype.is_int(), "y_offset must be a scalar integer"
    y_offset = _semantic.cast(y_offset, tl.int32)

    if pred is None:
        pred_handle = _semantic.builder.get_int1(True)
    else:
        pred = _semantic.to_tensor(pred)
        assert not pred.type.is_block(), "pred must be a scalar"
        pred_handle = _semantic.cast(pred, tl.int1).handle

    multicast = tl._unwrap_if_constexpr(multicast)
    assert isinstance(multicast, bool), f"multicast must be a constexpr bool, got {type(multicast).__name__}"
    result_handle = require_nv_mma_shared_layout(result, True, _semantic.builder)
    _semantic.builder.create_async_TMA_gather(
        desc.handle,
        x_offsets.handle,
        y_offset.handle,
        barrier.handle,
        result_handle,
        pred_handle,
        multicast,
    )


@tl.builtin
def async_descriptor_scatter(
    desc: tl.tensor_descriptor_base,
    source: tlx.buffered_tensor,
    x_offsets: tl.tensor,
    y_offset: tl.tensor,
    _semantic=None,
) -> None:
    """Asynchronously scatter rows from shared memory into global memory.

    ``desc`` must describe a 2D tensor with a one-row block. ``x_offsets``
    selects the destination row for each row of ``source``, while ``y_offset``
    is the common column offset. Use ``async_descriptor_store_wait`` before
    reusing the source buffer or consuming the global-memory result.
    """
    assert isinstance(desc, tl.tensor_descriptor_base), "desc must be a tensor descriptor"
    arch = _semantic.builder.options.arch
    try:
        capability = int(cuda_parse_arch(arch))
    except (TypeError, ValueError):
        raise NotImplementedError(
            f"tlx.async_descriptor_scatter is only available on Blackwell; got arch {arch!r}") from None
    if capability < 100:
        raise NotImplementedError(f"tlx.async_descriptor_scatter is only available on Blackwell; got arch {arch!r}")

    assert isinstance(source, tlx.buffered_tensor) and source.type.storage == tlx.storage_kind.smem, (
        "source must be a buffered tensor in SMEM")
    assert len(desc.block_shape) == 2, f"descriptor must be 2D, but got block shape {desc.block_shape}"
    assert int(desc.block_shape[0]) == 1, f"descriptor block must have 1 row, but got {desc.block_shape}"

    assert isinstance(x_offsets, tl.tensor) and x_offsets.type.is_block(), "x_offsets must be a tensor"
    assert len(x_offsets.shape) == 1, f"x_offsets must be 1D, but got shape {x_offsets.shape}"
    assert x_offsets.dtype in (tl.int16,
                               tl.int32), (f"x_offsets must have dtype int16 or int32, but got {x_offsets.dtype}")

    source_shape = [int(tl._unwrap_if_constexpr(dim)) for dim in source.shape]
    block_shape = [int(tl._unwrap_if_constexpr(dim)) for dim in desc.block_shape]
    num_rows = int(tl._unwrap_if_constexpr(x_offsets.shape[0]))
    assert source_shape == [num_rows, block_shape[1]
                            ], (f"source shape must be [{num_rows}, {block_shape[1]}], but got {source_shape}")
    assert source.dtype == desc.dtype, f"source dtype must match descriptor dtype {desc.dtype}, but got {source.dtype}"
    assert num_rows >= 8, f"descriptor scatter must have at least 8 rows, but got {num_rows}"
    assert num_rows % 4 == 0, f"descriptor scatter row count must be a multiple of 4, but got {num_rows}"
    assert source.dtype.primitive_bitwidth <= 32, (
        f"descriptor scatter dtype cannot be greater than 32 bits, but got {source.dtype}")
    min_cols = 32 // source.dtype.primitive_bitwidth * 8
    assert block_shape[1] >= min_cols, (
        f"descriptor scatter of {source.dtype} must have at least {min_cols} columns, but got {block_shape[1]}")

    if x_offsets.dtype == tl.int16:
        x_offsets = _semantic.cast(x_offsets, tl.int32)
    y_offset = _semantic.to_tensor(y_offset)
    assert not y_offset.type.is_block() and y_offset.dtype.is_int(), "y_offset must be a scalar integer"
    y_offset = _semantic.cast(y_offset, tl.int32)

    source_handle = require_nv_mma_shared_layout(source, False, _semantic.builder)
    _semantic.builder.create_async_TMA_scatter(
        desc.handle,
        x_offsets.handle,
        y_offset.handle,
        source_handle,
    )


def _amd_tdm_descriptor_layout(desc):
    """Compute the AMD TDM descriptor-compatible shared layout.

    Mirrors ``buildDefaultTDMDescriptorEncoding`` in
    ``third_party/amd/lib/TritonAMDGPUTransforms/Utility.cpp``.
    """
    ndim = len(desc.block_shape)
    order = list(reversed(range(ndim)))
    block_shape = [int(dim) for dim in desc.block_shape]
    elem_width = desc.dtype.primitive_bitwidth
    pad_interval = int(block_shape[order[0]])
    pad_amount = 128 // elem_width
    max_pad_interval = 256 * 32 // elem_width
    if pad_interval <= max_pad_interval:
        return tlx.padded_shared_layout_encoding.with_identity_for([(pad_interval, pad_amount)], block_shape, order)
    return tlx.layout(tlx.swizzled_layout.make_default(rank=ndim))


def _layouts_match(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, tlx.padded_shared_layout_encoding):
        return (actual.intervals == expected.intervals and actual.paddings == expected.paddings
                and actual.order == expected.order and actual.shape == expected.shape)
    if isinstance(actual, tlx.swizzled_shared_layout_encoding):
        return (actual.vectorSize == expected.vectorSize and actual.perPhase == expected.perPhase
                and actual.maxPhase == expected.maxPhase and actual.order == expected.order)
    return False


def _handle_i32_pred(pred, _semantic):
    pred = tl._unwrap_if_constexpr(pred)
    if isinstance(pred, bool):
        pred = int(pred)
    pred = _semantic.to_tensor(pred)
    if pred.type.is_int1():
        pred = _semantic.cast(pred, tl.int32)
    assert pred.type.is_int32(), f"Expected pred to be an int32 or int1 value, but got {pred.type}"
    return pred


def _updated_tensor_descriptor(desc, handle):
    if isinstance(desc, tl.tensor_descriptor):
        return tl.tensor_descriptor(handle, list(desc.shape.values), list(desc.strides.values), desc.block_type)
    return tl.tensor_descriptor_base(handle, desc.block_type)


@tl.builtin
def update_tensor_descriptor(
    desc: tl.tensor_descriptor_base,
    add_offsets: Optional[list[tl.tensor]] = None,
    set_bounds: Optional[list[tl.tensor]] = None,
    pred: tl.tensor = None,
    clamp_bounds: tl.constexpr = False,
    _semantic=None,
) -> tl.tensor_descriptor_base:
    """Return a new AMD TDM descriptor with selected fields updated.

    ``add_offsets`` advances the tile position in element units without
    changing its bounds. ``set_bounds`` rewrites the absolute per-dimension
    bounds, while ``pred`` replaces the inherited descriptor predicate.
    ``clamp_bounds=True`` derives the remaining bounds by subtracting the
    offsets; it requires ``add_offsets`` and is mutually exclusive with
    ``set_bounds``.
    """
    assert isinstance(desc, tl.tensor_descriptor_base)
    arch = _semantic.builder.options.arch
    assert is_amd_tdm_target(arch), (
        f"update_tensor_descriptor is only available on AMD TDM-capable targets, got arch={arch}")
    if add_offsets is None and set_bounds is None and pred is None:
        raise ValueError("tlx.update_tensor_descriptor requires at least one of add_offsets, set_bounds, pred")

    clamp_bounds = bool(tl._unwrap_if_constexpr(clamp_bounds))
    if clamp_bounds:
        if add_offsets is None:
            raise ValueError("tlx.update_tensor_descriptor: clamp_bounds requires add_offsets")
        if set_bounds is not None:
            raise ValueError("tlx.update_tensor_descriptor: clamp_bounds and set_bounds are mutually exclusive")

    rank = len(desc.block_shape)
    add_offset_handles = []
    if add_offsets is not None:
        if len(add_offsets) != rank:
            raise ValueError(f"add_offsets must have length {rank} (descriptor rank), got {len(add_offsets)}")
        add_offset_handles = _semantic._convert_to_ir_values(add_offsets, require_i64=False)

    set_bounds_handles = []
    if set_bounds is not None:
        if len(set_bounds) != rank:
            raise ValueError(f"set_bounds must have length {rank} (descriptor rank), got {len(set_bounds)}")
        set_bounds_handles = _semantic._convert_to_ir_values(set_bounds, require_i64=False)

    pred_handle = None
    if pred is not None:
        pred_handle = _handle_i32_pred(pred, _semantic).handle

    handle = _semantic.builder.create_update_tensor_descriptor(
        desc.handle,
        add_offset_handles,
        set_bounds_handles,
        pred_handle,
        clamp_bounds,
    )
    return _updated_tensor_descriptor(desc, handle)


@tl.builtin
def async_amd_descriptor_load(
    desc: tl.tensor_descriptor_base,
    result: tlx.buffered_tensor,
    offsets: Optional[list[tl.tensor]] = None,
    pred: tl.tensor = None,
    clamp_bounds: tl.constexpr = True,
    cache_modifier: str = "",
    _semantic=None,
) -> tlx.async_token:
    """Asynchronous descriptor load from global to a local buffer (AMD).

    Lowers to ``amdgpu.async_tdm_copy_global_to_local``; synchronize with
    :func:`async_amd_descriptor_wait`.

    Pass a descriptor positioned by :func:`update_tensor_descriptor` with
    ``offsets=None`` to avoid a redundant update. Supplying ``offsets`` is a
    convenience that advances the descriptor and clamps its remaining bounds
    by default; set ``clamp_bounds=False`` for position-only advancement.

    ``cache_modifier`` accepts the same load cache hints as ``tl.load``;
    ``".cs"`` requests streaming access. The default preserves normal caching.

    Available only on AMD TDM-capable targets (gfx1250+).
    """
    assert isinstance(desc, tl.tensor_descriptor_base)
    arch = _semantic.builder.options.arch
    assert is_amd_tdm_target(arch), (
        f"async_amd_descriptor_load is only available on AMD TDM-capable targets, got arch={arch}")
    ndim = len(desc.block_shape)
    if offsets is not None:
        assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"

    layout = result.type.layout
    if (not getattr(layout, "_tlx_default", False)
            and not isinstance(layout, (tlx.padded_shared_layout_encoding, tlx.partitioned_shared_layout_encoding))):
        expected_layout = _amd_tdm_descriptor_layout(desc)
        if not _layouts_match(layout, expected_layout):
            warnings.warn(
                "tlx.async_amd_descriptor_load destination layout may be incompatible with AMD descriptor layout; "
                f"expected {expected_layout}, got {layout}. Omit `layout=` from `tlx.local_alloc` "
                "to let TLXInsertRequireLayout auto-propagate a descriptor-compatible encoding.",
                UserWarning,
                stacklevel=2,
            )

    positioned_desc = desc.handle
    if offsets is not None:
        offsets_handles = _semantic._convert_to_ir_values(offsets, require_i64=False)
        clamp_bounds = bool(tl._unwrap_if_constexpr(clamp_bounds))
        pred32 = _handle_i32_pred(True if pred is None else pred, _semantic)
        positioned_desc = _semantic.builder.create_update_tensor_descriptor(
            desc.handle,
            offsets_handles,
            [],
            pred32.handle,
            clamp_bounds,
        )
    elif pred is not None:
        pred32 = _handle_i32_pred(pred, _semantic)
        positioned_desc = _semantic.builder.create_update_tensor_descriptor(
            desc.handle,
            [],
            [],
            pred32.handle,
            False,
        )
    token_handle = _semantic.builder.create_async_tdm_copy_global_to_local(
        positioned_desc,
        result.handle,
        None,
    )
    if cache_modifier:
        cache = _semantic._str_to_load_cache_modifier(cache_modifier)
        token_handle.set_attr("cache", _semantic.builder.get_int32_attr(cache.value))
    return tlx.async_token(token_handle)


@tl.builtin
def async_amd_descriptor_load_fused(
    members,
    cache_modifier: str = "",
    multicast_masks=None,
    _semantic=None,
) -> tlx.async_token:
    """Emit one fused AMD TDM load for two to four members.

    Each member is ``(positioned_desc, destination, warp_used_hint)``. The
    descriptor must already carry its tile offsets, predicate, and bounds; use
    :func:`update_tensor_descriptor` before this operation when needed. Member
    hints must be legal, pairwise-disjoint bitmasks. All members share one
    cache modifier.

    ``multicast_masks`` optionally supplies a scalar integer recipient mask
    for each member in the physical cluster, configured by ``num_ctas`` or
    ``ctas_per_cga``. Explicit masks override layout-derived multicast.
    Bit n selects CTA n; zero disables multicast for that member. Each mask
    must select at most five recipients on gfx1250, including when its value
    is computed at runtime. Each recipient must issue the same source request
    to the same LDS offset.
    Only CTAs which issue matching requests receive a combined load. Late
    requests are serviced separately after timeout, so cluster synchronization
    is optional and only improves sharing. Each CTA must still synchronize its
    local shared-memory accesses and wait for its own load completion.
    Omit the masks to infer multicast from distributed tensor layouts.
    """
    arch = _semantic.builder.options.arch
    assert is_amd_tdm_target(arch), (
        f"async_amd_descriptor_load_fused is only available on AMD TDM-capable targets, got arch={arch}")
    members = tl._unwrap_if_constexpr(members)
    if not 2 <= len(members) <= 4:
        raise ValueError(f"async_amd_descriptor_load_fused requires 2 to 4 members, got {len(members)}")

    desc_handles = []
    dest_handles = []
    warp_used_hints = []
    rank = None
    for index, member in enumerate(members):
        member = tl._unwrap_if_constexpr(member)
        if len(member) != 3:
            raise ValueError("fused TDM members must be (descriptor, destination, warp_used_hint) tuples")
        desc, dest, warp_used_hint = member
        if not isinstance(desc, tl.tensor_descriptor_base):
            raise TypeError(f"fused TDM member {index}: expected a tensor descriptor")
        if not isinstance(dest, tlx.buffered_tensor):
            raise TypeError(f"fused TDM member {index}: expected a buffered tensor destination")
        if rank is None:
            rank = len(desc.block_shape)
        if len(desc.block_shape) != rank:
            raise ValueError("fused TDM requires all descriptors to have the same rank")
        warp_used_hint = tl._unwrap_if_constexpr(warp_used_hint)
        if warp_used_hint is None:
            raise ValueError(f"fused TDM member {index}: warp_used_hint is required")
        desc_handles.append(desc.handle)
        dest_handles.append(dest.handle)
        warp_used_hints.append(int(warp_used_hint))

    mask_handles = []
    multicast_masks = tl._unwrap_if_constexpr(multicast_masks)
    if multicast_masks is not None:
        if len(multicast_masks) != len(members):
            raise ValueError("fused TDM requires one multicast mask per member")
        options = _semantic.builder.options
        cluster_size = (options.ctas_per_cga or (options.num_ctas, 1, 1))[0]
        for mask in multicast_masks:
            mask = tl._unwrap_if_constexpr(mask)
            if isinstance(mask, int) and not 0 <= mask < (1 << cluster_size):
                raise ValueError("multicast mask names a CTA outside the cluster")
            if isinstance(mask, int) and mask.bit_count() > 5:
                raise ValueError("multicast masks support at most 5 recipients")
            mask = _semantic.to_tensor(mask)
            if mask.type.is_block() or not mask.dtype.is_int():
                raise TypeError("multicast masks must be scalar integers")
            mask_handles.append(_semantic.cast(mask, tl.int32).handle)

    cache = _semantic._str_to_load_cache_modifier(cache_modifier)
    token_handle = _semantic.builder.create_async_tdm_fused_copy_global_to_local(
        desc_handles,
        dest_handles,
        warp_used_hints,
        cache,
        mask_handles,
    )
    return tlx.async_token(token_handle)


@tl.builtin
def async_amd_descriptor_store(
    desc: tl.tensor_descriptor_base,
    source: tlx.buffered_tensor,
    offsets: Optional[list[tl.tensor]] = None,
    clamp_bounds: tl.constexpr = True,
    _semantic=None,
) -> None:
    """Asynchronous descriptor store from a local buffer to global (AMD).

    Lowers to ``amdgpu.async_tdm_copy_local_to_global``; synchronize with
    :func:`async_amd_descriptor_wait`.

    ``offsets=None`` stores through an already positioned descriptor. When
    offsets are supplied, the convenience update clamps remaining bounds by
    default; set ``clamp_bounds=False`` for position-only advancement.

    Available only on AMD TDM-capable targets (gfx1250+).
    """
    assert isinstance(desc, tl.tensor_descriptor_base)
    arch = _semantic.builder.options.arch
    assert is_amd_tdm_target(arch), (
        f"async_amd_descriptor_store is only available on AMD TDM-capable targets, got arch={arch}")
    ndim = len(desc.block_shape)
    if offsets is not None:
        assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"

    layout = source.type.layout
    if (not getattr(layout, "_tlx_default", False) and not isinstance(layout, tlx.padded_shared_layout_encoding)):
        expected_layout = _amd_tdm_descriptor_layout(desc)
        if not _layouts_match(layout, expected_layout):
            warnings.warn(
                "tlx.async_amd_descriptor_store source layout may be incompatible with AMD descriptor layout; "
                f"expected {expected_layout}, got {layout}. Omit `layout=` from `tlx.local_alloc` "
                "to let TLXInsertRequireLayout auto-propagate a descriptor-compatible encoding.",
                UserWarning,
                stacklevel=2,
            )

    positioned_desc = desc.handle
    if offsets is not None:
        clamp_bounds = bool(tl._unwrap_if_constexpr(clamp_bounds))
        offsets_handles = _semantic._convert_to_ir_values(offsets, require_i64=False)
        positioned_desc = _semantic.builder.create_update_tensor_descriptor(
            desc.handle,
            offsets_handles,
            [],
            None,
            clamp_bounds,
        )
    _semantic.builder.create_async_tdm_copy_local_to_global(
        positioned_desc,
        source.handle,
        None,
    )


@tl.builtin
def amd_descriptor_prefetch_tensor(
    desc: tl.tensor_descriptor_base,
    offsets: list[tl.tensor],
    pred: tl.tensor = None,
    speculative: bool = False,
    _semantic=None,
) -> None:
    """L2 prefetch hint for an AMD descriptor tile.

    Lowers to ``amdgpu.tdm_prefetch``. Fire-and-forget — not counted by
    :func:`async_amd_descriptor_wait`.

    Available only on AMD TDM-capable targets (gfx1250+).
    """
    assert isinstance(desc, tl.tensor_descriptor_base)
    arch = _semantic.builder.options.arch
    assert is_amd_tdm_target(arch), (
        f"amd_descriptor_prefetch_tensor is only available on AMD TDM-capable targets, got arch={arch}")
    speculative = tl._unwrap_if_constexpr(speculative)
    ndim = len(desc.block_shape)
    assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"
    offsets_handles = _semantic._convert_to_ir_values(offsets, require_i64=False)
    if pred is None:
        pred_handle = _semantic.builder.get_int1(True)
    else:
        pred_handle = pred.handle
    _semantic.builder.create_tdm_prefetch(
        desc.handle,
        offsets_handles,
        pred_handle,
        bool(speculative),
    )


@tl.builtin
def async_amd_descriptor_wait(
    pendings: tl.constexpr = 0,
    tokens: Optional[list[tlx.async_token]] = None,
    _semantic=None,
) -> tlx.async_token:
    """Wait for outstanding AMD async descriptor operations.

    Lowers to ``amdgpu.async_tdm_wait``.

    Available only on AMD TDM-capable targets (gfx1250+).
    """
    arch = _semantic.builder.options.arch
    assert is_amd_tdm_target(arch), (
        f"async_amd_descriptor_wait is only available on AMD TDM-capable targets, got arch={arch}")
    pendings = tl._unwrap_if_constexpr(pendings)
    tokens = tokens or []
    assert not (tokens and pendings != 0), ("async_amd_descriptor_wait: pass either `pendings` or `tokens`, not both")
    handles = [t.handle for t in tokens]
    return tlx.async_token(_semantic.builder.create_async_tdm_wait(handles, pendings))


@tl.builtin
def async_descriptor_prefetch_tensor(
    desc: tl.tensor_descriptor_base,
    offsets: list[tl.tensor],
    pred: tl.tensor = None,
    eviction_policy: str = "",
    _semantic=None,
) -> None:
    """
    Hint the hardware to prefetch a tensor tile from global memory into L2 cache using TMA.

    NV-only. AMD users should call :func:`amd_descriptor_prefetch_tensor` instead.
    """
    assert isinstance(desc, tl.tensor_descriptor_base)
    arch = _semantic.builder.options.arch
    if isinstance(arch, str) and arch.startswith("gfx"):
        raise NotImplementedError(f"tlx.async_descriptor_prefetch_tensor is NV-only; got AMD arch '{arch}'. "
                                  "Use tlx.amd_descriptor_prefetch_tensor on TDM-capable AMD targets (gfx1250+).")
    assert eviction_policy in ("", "evict_first", "evict_last"), (
        f"eviction_policy must be '', 'evict_first', or 'evict_last', got '{eviction_policy}'")
    ndim = len(desc.block_shape)
    assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"
    offsets = _semantic._convert_to_ir_values(offsets, require_i64=False)
    eviction = _semantic._str_to_eviction_policy(eviction_policy)
    if pred is None:
        pred_handle = _semantic.builder.get_int1(True)
    else:
        pred_handle = pred.handle
    _semantic.builder.create_async_TMA_prefetch(
        desc.handle,
        offsets,
        pred_handle,
        eviction,
    )


@tl.builtin
def prefetch(pointer, level="L2", mask=None, tensormap=False, _semantic=None):
    """
    Issue a non-blocking prefetch hint for pointer-based scattered/gather loads.

    Unlike `async_descriptor_prefetch_tensor` which works on tensor descriptors,
    this supports raw pointer tensors. It emits per-element
    ``prefetch.global.{L1|L2}`` PTX instructions.

    Args:
        pointer: Tensor of pointers to prefetch.
        level: Cache level to prefetch into. ``"L1"`` prefetches into L1+L2,
               ``"L2"`` (default) prefetches into L2 only.
        mask: Optional boolean tensor. Only elements where mask is True are
              prefetched.
        tensormap: If True, ignore `level` and `mask`, and issue a prefetch for
              the TMA descriptor (tensormap) in `pointer`. This is a perf hint to warm
              up the descriptor for following TMA accesses
    """
    if tensormap:
        _semantic.builder.create_prefetch_tensormap(pointer.handle)
        return
    assert level in ("L1", "L2"), f"level must be 'L1' or 'L2', got '{level}'"
    if level == "L1":
        cache = _semantic._str_to_load_cache_modifier(".ca")
    else:
        cache = _semantic._str_to_load_cache_modifier(".cg")
    mask_handle = mask.handle if mask is not None else None
    _semantic.builder.create_prefetch(pointer.handle, mask_handle, cache)


@tl.builtin
def async_descriptor_store(
    desc: tl.tensor_descriptor_base,
    source: tlx.buffered_tensor,
    offsets: list[tl.tensor],
    eviction_policy: str = "",
    store_reduce: str = "",
    _semantic=None,
) -> None:
    """
    Asynchronously store data from shared memory to global memory using TMA.

    NV-only. AMD users should call :func:`async_amd_descriptor_store` instead.

    Args:
        desc: Tensor descriptor for the destination
        source: Source buffer in shared memory
        offsets: List of offsets for each dimension
        eviction_policy: Cache eviction policy ("", "evict_first", "evict_last")
        store_reduce: Atomic reduction kind ("", "add", "min", "max", "and", "or", "xor")
    """
    assert isinstance(desc, tl.tensor_descriptor_base)
    arch = _semantic.builder.options.arch
    if isinstance(arch, str) and arch.startswith("gfx"):
        raise NotImplementedError(f"tlx.async_descriptor_store is NV-only; got AMD arch '{arch}'. "
                                  "Use tlx.async_amd_descriptor_store on TDM-capable AMD targets (gfx1250+).")
    eviction_policy = tl._unwrap_if_constexpr(eviction_policy)
    store_reduce = tl._unwrap_if_constexpr(store_reduce)
    assert eviction_policy in ("", "evict_first", "evict_last"), (
        f"eviction_policy must be '', 'evict_first', or 'evict_last', got '{eviction_policy}'")
    assert store_reduce in ("", "add", "min", "max", "and", "or", "xor"), (
        f"store_reduce must be '', 'add', 'min', 'max', 'and', 'or', or 'xor', got '{store_reduce}'")
    ndim = len(desc.block_shape)
    assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"
    source_handle = require_nv_mma_shared_layout(source, True, _semantic.builder)
    offsets = _semantic._convert_to_ir_values(offsets, require_i64=False)

    evict = ir.EVICTION_POLICY.NORMAL
    if eviction_policy == "evict_first":
        evict = ir.EVICTION_POLICY.EVICT_FIRST
    elif eviction_policy == "evict_last":
        evict = ir.EVICTION_POLICY.EVICT_LAST

    if store_reduce == "":
        # Regular store
        _semantic.builder.create_async_TMA_store(desc.handle, offsets, source_handle, evict)
    else:
        # Atomic reduce store
        reduce_kind_map = {
            "add": ir.DESCRIPTOR_REDUCE_KIND.ADD,
            "min": ir.DESCRIPTOR_REDUCE_KIND.MIN,
            "max": ir.DESCRIPTOR_REDUCE_KIND.MAX,
            "and": ir.DESCRIPTOR_REDUCE_KIND.AND,
            "or": ir.DESCRIPTOR_REDUCE_KIND.OR,
            "xor": ir.DESCRIPTOR_REDUCE_KIND.XOR,
        }
        reduce_kind = reduce_kind_map[store_reduce]
        _semantic.builder.create_async_TMA_reduce(reduce_kind, desc.handle, offsets, source_handle, evict)


@tl.builtin
def async_store(
    dst_global_ptr: tl.tensor,
    src_smem: tlx.buffered_tensor,
    size: tl.tensor,
    store_reduce: str = "",
    _semantic=None,
) -> None:
    """
    Asynchronously copies `size` bytes from shared memory to global memory using
    cp.async.bulk.global.shared::cta.bulk_group. Completion is tracked via
    cp.async.bulk.commit_group / cp.async.bulk.wait_group (use
    async_descriptor_store_wait to wait).

    With `store_reduce`, the source elements are instead reduced into global
    memory with cp.reduce.async.bulk, the non-tensor (no tensor map) form of a
    TMA reduce. The source and destination element types must match and pick
    the PTX type, which must be one of:

    - "add": .u32, .s32, .u64, .f32, .f64, .f16, .bf16 (int64 also uses .u64,
      since the bits are the same; .f16/.bf16 add is emitted with .noftz)
    - "min", "max": .u32, .s32, .u64, .s64, .f16, .bf16
    - "and", "or", "xor": .b32, .b64
    - "inc", "dec": .u32

    The predicate (threadIdx.x == 0) is auto-generated in the LLVM lowering.

    Args:
        dst_global_ptr: Pointer to destination in global memory.
        src_smem: Shared memory buffer.
        size: Number of bytes to copy (must be a multiple of 16).
        store_reduce: "" for a plain copy (default), or "add", "min", "max",
            "and", "or", "xor", "inc", or "dec". Integer MIN/MAX use the
            element type's signedness.
    """
    store_reduce = tl._unwrap_if_constexpr(store_reduce)
    reduce_kind_map = {
        "add": ir.DESCRIPTOR_REDUCE_KIND.ADD,
        "min": ir.DESCRIPTOR_REDUCE_KIND.MIN,
        "max": ir.DESCRIPTOR_REDUCE_KIND.MAX,
        "and": ir.DESCRIPTOR_REDUCE_KIND.AND,
        "or": ir.DESCRIPTOR_REDUCE_KIND.OR,
        "xor": ir.DESCRIPTOR_REDUCE_KIND.XOR,
        "inc": ir.DESCRIPTOR_REDUCE_KIND.INC,
        "dec": ir.DESCRIPTOR_REDUCE_KIND.DEC,
    }
    assert store_reduce == "" or store_reduce in reduce_kind_map, (
        f"store_reduce must be '', 'add', 'min', 'max', 'and', 'or', 'xor', 'inc', or 'dec', got {store_reduce!r}")
    reduce_kind = ir.DESCRIPTOR_REDUCE_KIND.NONE
    reduce_signed = False
    if store_reduce:
        dst_dtype = dst_global_ptr.dtype.element_ty
        assert src_smem.dtype == dst_dtype, (
            f"async_store reduction source and destination types must match, got {src_smem.dtype} and {dst_dtype}")
        reduce_kind = reduce_kind_map[store_reduce]
        reduce_signed = dst_dtype.is_int_signed()
    if isinstance(size, tl.constexpr):
        size_handle = _semantic._convert_elem_to_ir_value(size.value, require_i64=False)
    elif isinstance(size, tl.tensor):
        size_handle = size.handle
    else:
        size_handle = _semantic._convert_elem_to_ir_value(size, require_i64=False)
    _semantic.builder.create_async_store(src_smem.handle, dst_global_ptr.handle, size_handle, reduce_kind,
                                         reduce_signed)


@tl.builtin
def async_descriptor_store_wait(
    pendings: tl.constexpr,
    read_only: tl.constexpr = False,
    _semantic=None,
) -> None:
    """
    Wait for completion of prior asynchronous TMA store operations.

    With ``read_only=True``, only wait until the stores have finished reading
    their shared-memory sources (``cp.async.bulk.wait_group.read``), not until
    their writes are visible in global memory. That is enough before the source
    buffer is written again.
    """
    pendings = tl._unwrap_if_constexpr(pendings)
    read_only = tl._unwrap_if_constexpr(read_only)
    assert isinstance(read_only, bool), f"read_only must be a constexpr bool, got {type(read_only).__name__}"
    _semantic.builder.create_async_TMA_store_wait(pendings, read_only)


@tl.builtin
def fence(scope: tl.constexpr, _semantic=None) -> None:
    """
    Memory fence with the specified scope.

    Args:
        scope: "gpu" for device-scope fence ordering global/shared
                   memory writes visible to all GPU threads.
               "sys" for system-scope fence also visible to host CPU.
               "async_shared" for CTA-scope proxy fence ordering async shared
                   memory operations (e.g. between local_store and TMA store).
               "async_shared_cluster" for cluster-scope proxy fence ordering
                   cross-CTA async shared memory operations.

    PTX equivalents:
        scope="gpu"                  → fence.acq_rel.gpu
        scope="sys"                  → fence.acq_rel.sys
        scope="async_shared"         → fence.proxy.async.shared::cta
        scope="async_shared_cluster" → fence.proxy.async.shared::cluster

    AMD supports "gpu" and "sys" as device- and system-scope fences,
    respectively, but does not support "async_shared_cluster".

    On AMD, "async_shared" orders a wave's shared-memory writes before TDM
    stores: call it in every wave that wrote shared memory, before the barrier
    that orders those writes with the TDM store. It is needed on gfx1250,
    where the TDM store can otherwise read stale data, and lowers to nothing
    on other AMD targets. Unlike the NVIDIA fence, it does not order TDM
    loads with shared-memory accesses.
    """
    scope = tl._unwrap_if_constexpr(scope)
    arch = _semantic.builder.options.arch
    is_amd = isinstance(arch, str) and arch.startswith("gfx")
    if is_amd and scope == "async_shared":
        _semantic.builder.create_amd_fence_async_shared()
    elif is_amd and scope == "async_shared_cluster":
        raise ValueError("fence scope 'async_shared_cluster' is not supported on AMD targets")
    elif scope in ("async_shared", "async_shared_cluster"):
        _semantic.builder.create_fence_async_shared(scope == "async_shared_cluster")
    elif scope in ("gpu", "sys"):
        _semantic.builder.create_threadfence(scope)
    else:
        raise ValueError("fence scope must be 'gpu', 'sys', 'async_shared', or "
                         f"'async_shared_cluster', got '{scope}'")


@tl.builtin
def fence_async_shared(_semantic=None) -> None:
    """Deprecated: use ``fence("async_shared")`` instead."""
    _semantic.builder.create_fence_async_shared(False)


@tl.builtin
def allocate_tensor_descriptor(
    num: tl.constexpr,
    _semantic=None,
) -> tlx.tensor_descriptor_ptr:
    """
    Allocates buffer in global memory for tensor descriptor storage with builtin parameters
    (nbytes=128, alignment=128) and returns a tensor descriptor pointer.
    The returned pointer advances by 128 bytes when incremented by 1 (ptr + 1).
    Supports indexing operation: ptr[i] to access the i-th descriptor.

    :param num: Number of tensor descriptors to allocate
    :return: A tensor_descriptor_ptr with 128-byte stride semantics and num tracking
    """
    if not isinstance(num, tl.constexpr):
        raise ValueError("`num` must be a constexpr")

    # Use builtin values for tensor descriptor allocation
    unwrapped_num = tl._unwrap_if_constexpr(num)
    descriptor_size = 128
    nbytes = descriptor_size * unwrapped_num
    alignment = 128

    tensor_handle = _semantic.builder.create_global_scratch_alloc(nbytes, alignment)

    # Return a tensor_descriptor_ptr which has built-in 128-byte stride semantics
    # Pass num and descriptor_size so the type knows how many descriptors it can access
    return tlx.tensor_descriptor_ptr(tensor_handle, unwrapped_num, descriptor_size)


@tl.builtin
def make_tensor_descriptor(
    desc_ptr: tlx.tensor_descriptor_ptr | None,
    base: tl.tensor,
    shape: list[tl.tensor],
    strides: list[tl.tensor],
    block_shape: list[tl.constexpr],
    padding_option="zero",
    _semantic=None,
) -> tl.tensor_descriptor_base:
    """
    Create a TMA descriptor on device for loading/storing data from global memory.

    This function creates a tt.make_tensor_descriptor operation that can be used with
    async TMA operations for efficient data movement.

    .. note::
        The `desc_ptr` parameter is optional. If provided, the descriptor will use the
        provided tensor descriptor pointer (from tlx.allocate_tensor_descriptor). If None, the
        compiler will automatically allocate global scratch memory for the descriptor.

    :param desc_ptr: Optional tensor_descriptor_ptr for descriptor storage (from tlx.allocate_tensor_descriptor). Pass None to auto-allocate.
    :param base: Base pointer to the tensor in global memory
    :param shape: List of tensor dimensions (dynamic, runtime values)
    :param strides: List of tensor strides (dynamic, runtime values)
    :param block_shape: Shape of the block to be loaded/stored (compile-time constants)
    :param padding_option: Padding option for out-of-bounds accesses (default: "zero")

    Example:
    --------
    .. code-block:: python

        # Allocate storage for descriptors
        desc_ptrs = tlx.allocate_tensor_descriptor(num=2)

        # Create a 2D tensor descriptor at index 0
        tlx.make_tensor_descriptor(
            desc_ptr=desc_ptrs[0],
            base=tensor_ptr,
            shape=[M, N],
            strides=[N, tl.constexpr(1)],
            block_shape=[64, 64],
        )

        # Reinterpret the descriptor for TMA operations
        desc = tlx.reinterpret_tensor_descriptor(
            desc_ptr=desc_ptrs[0],
            block_shape=[64, 64],
            dtype=tl.float16,
        )

        # Use with async TMA load
        tlx.async_descriptor_load(desc, buffer, offsets=[m_offset, n_offset], barrier=mbar)
    """
    # Type check desc_ptr
    if desc_ptr is not None and not isinstance(desc_ptr, tlx.tensor_descriptor_ptr):
        raise TypeError(f"desc_ptr must be None or tlx.tensor_descriptor_ptr, got {type(desc_ptr)}. "
                        f"Use tlx.allocate_tensor_descriptor() to allocate descriptor storage.")
    ndim = len(shape)
    if not (1 <= ndim <= 5):
        raise ValueError(f"Expected 1 <= ndim <= 5 but got {ndim} dimensions")
    if len(strides) != ndim:
        raise ValueError(f"Expected {ndim} strides but got {len(strides)}")
    if len(block_shape) != ndim:
        raise ValueError(f"Expected block_shape to have {ndim} dimensions but got {len(strides)}")
    assert isinstance(base.dtype, tl.pointer_type)
    elem_size = base.dtype.element_ty.primitive_bitwidth // 8
    contig_dim_size = tl._unwrap_if_constexpr(block_shape[-1])
    if contig_dim_size * elem_size < 16:
        raise ValueError(
            f"Descriptor block shape must have at least 16 bytes in the last dimension, but got {contig_dim_size} * {elem_size} = {contig_dim_size * elem_size} bytes"
        )

    last_stride = tl._unwrap_if_constexpr(strides[-1])
    if last_stride != 1:
        raise ValueError(f"Tensor descriptor last dim must be 1 but got {last_stride}")

    shape = [_semantic.make_scalar(x, tl.int32) for x in shape]
    strides = [_semantic.make_scalar(tl._unwrap_if_constexpr(x), tl.int64) for x in strides]

    # Check whether `block_shape` is static
    block_shape = tl._unwrap_shape(block_shape)

    assert isinstance(base.type, tl.pointer_type)
    block_type = tl.block_type(base.type.element_ty, block_shape)
    base_handle = base.handle
    is_signed_int = base.type.element_ty.is_int_signed()

    padding = _semantic._str_to_padding_option(padding_option)

    if base.type.element_ty.is_int() and padding == ir.PADDING_OPTION.PAD_NAN:
        raise ValueError("Padding option `nan` is not supported for integer blocks")

    desc_handle = desc_ptr.handle if desc_ptr is not None else None
    if desc_handle:
        handle = _semantic.builder.create_make_tensor_descriptor(
            base_handle,
            [s.handle for s in shape],
            [s.handle for s in strides],
            desc_handle,
            block_shape,
            is_signed_int,
            padding,
        )
    else:
        handle = _semantic.builder.create_make_tensor_descriptor(
            base_handle,
            [s.handle for s in shape],
            [s.handle for s in strides],
            block_shape,
            is_signed_int,
            padding,
        )
    return tl.tensor_descriptor(handle, shape, strides, block_type)


@tl.builtin
def reinterpret_tensor_descriptor(
    desc_ptr: tlx.tensor_descriptor_ptr,
    block_shape: list[tl.constexpr],
    dtype: tl.dtype,
    _semantic=None,
) -> tl.tensor_descriptor_base:
    """
    Reinterpret a tensor descriptor pointer as a TMA-backed tensor descriptor object.

    This function creates a tensor descriptor from a tensor_descriptor_ptr
    (e.g., from tlx.allocate_tensor_descriptor). This is useful when you have
    allocated descriptor storage and need to convert it to a tensor descriptor
    for use with TMA operations.

    :param desc_ptr: A tensor_descriptor_ptr pointing to the TMA descriptor
    :param block_shape: Shape of the block to be loaded/stored (compile-time constants)
    :param dtype: Data type of the tensor elements

    Example:
    --------
    .. code-block:: python

        # Allocate storage for 4 tensor descriptors
        desc_ptrs = tlx.allocate_tensor_descriptor(num=4)

        # Reinterpret the first descriptor
        desc = tlx.reinterpret_tensor_descriptor(
            desc_ptr=desc_ptrs[0],
            block_shape=[64],
            dtype=tl.int16,
        )

        # Now you can use desc with TMA operations
        tlx.async_descriptor_load(desc, buffer, offsets=[0], barrier=mbar)
    """
    # Type check desc_ptr
    if not isinstance(desc_ptr, tlx.tensor_descriptor_ptr):
        raise TypeError(f"desc_ptr must be tlx.tensor_descriptor_ptr, got {type(desc_ptr)}. "
                        f"Use tlx.allocate_tensor_descriptor() to allocate descriptor storage.")

    # Extract the IR handle from the tensor_descriptor_ptr
    # Create a tl.tensor wrapper for compatibility with reinterpret_tensor_descriptor
    ptr_type = tl.pointer_type(tl.int8)
    tensor_wrapper = tl.tensor(desc_ptr.handle, ptr_type)

    block_ty = tl.block_type(tl._unwrap_if_constexpr(dtype), block_shape)
    return _semantic.reinterpret_tensor_descriptor(tensor_wrapper, block_ty)
