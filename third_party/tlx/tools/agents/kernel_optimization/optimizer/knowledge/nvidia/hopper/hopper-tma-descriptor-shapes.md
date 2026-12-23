# Hopper TMA Descriptor Shapes

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels that construct TMA descriptors — host `TensorDescriptor` or device `tl.make_tensor_descriptor` — and hit one of the shape pitfalls below. Skip entirely for pointer-load-only kernels.

## Collapse High-Rank Tensors To Flat 2D

Prefer one flat 2D host descriptor (host descriptors support up to rank 5, but flat 2D is the performant shape): collapse all leading axes into the row axis, and decode the per-program row offset at every load site.

```python
desc = TensorDescriptor(t, shape=[LEADING * M, N], strides=[N, 1],
                        block_shape=[BLOCK_M, N])
base = off_0.to(tl.int64) * stride_0 + off_1.to(tl.int64) * stride_1
row = (base // stride_m + pid_m * BLOCK_M).to(tl.int32)
x = desc.load([row, 0])
```

Compute offsets in `int64` and downcast to `int32` at the load (TMA coords must be `int32`). Use symbolic strides to stay layout-agnostic, apply one decode form uniformly to every operand, and assert the assumed contiguity (`t.stride()`) in the launch wrapper — a non-contiguous tensor silently corrupts loads.

## Transpose In Registers, Not In The Descriptor

TMA descriptors describe actual DRAM layout and have no `order=` parameter: swapping `shape`/`strides` to mimic block-ptr `order=(0,1)` fails the stride-1 alignment check or gathers wrong bytes. Build the descriptor for the layout you actually have, then transpose after the load. That transpose is free only for fp16/bf16 on MMAv3, where either operand order can stay in SMEM. Fp8 gets K-major SMEM forced, so keep K contiguous in memory — A as `[M, K]`, B usually as `[N, K]` loaded and transposed. The other order still computes through a register transpose, but the compiler warns that it has disabled the pipelined load for that operand.

```python
x = desc.load([row, col]).T   # or x = tl.trans(desc.load([row, col]))
out = tl.dot(other, x)
```

On square tiles (`BLOCK_M == BLOCK_N`) a missing `.T` stays shape-valid and silently computes the un-transposed product — check transposes explicitly. Layout choice does depend on dtype on Hopper, as above, but you express that by choosing the operand's real memory layout; never fake K-major by swapping `shape` and `strides` on a tensor that isn't.

## Rebind block_shape Per Autotune Config

A host descriptor uploads `block_shape` at construction, but the autotuner reuses one descriptor across `BLOCK` configs — without intervention, non-matching configs crash or load wrong tiles. Attach a `pre_hook` to EVERY `triton.Config` that mutates `block_shape` in place after config selection; build the launch descriptor with a `[1, 1]` placeholder.

```python
def _pre_hook(nargs):
    if not isinstance(nargs["desc_a"], TensorDescriptor):
        return  # device-TMA path passes raw tensors
    nargs["desc_a"].block_shape = [nargs["BLOCK_M"], nargs["INNER"]]
triton.Config(dict(BLOCK_M=BM), num_stages=s, num_warps=w, pre_hook=_pre_hook)
```

Read optional kwargs via `nargs.get`, and mirror every orientation choice (transpose vs natural) inside the hook. Never put `pre_hook` on the `@autotune` decorator — it fires only from `triton.Config`. Device-side `tl.make_tensor_descriptor` needs no hook: its `block_shape` is a per-launch constexpr.

## Subdivide Cooperative-Axis Descriptors

In a cooperative warp-spec kernel (`NUM_CONSUMER_GROUPS >= 2` on one tile, see `hopper-warp-spec-consumer-patterns.md`), each group issues only its `(BLOCK // NUM_CONSUMER_GROUPS, ...)` sub-strip — the descriptor BLOCK is the per-issue size. Subdivide cooperated-axis BLOCK shapes, leave orthogonal-axis descriptors FULL, and keep global shapes full:

```python
fill_2d("coop_op",  ptr, O, I, META["BLOCK_O"] // META["NUM_CONSUMER_GROUPS"], META["BLOCK_I"], es)
fill_2d("shared_op", ptr, O, I, META["BLOCK_O"], META["BLOCK_I"], es)  # orthogonal: FULL
```

Keep the kernel body unchanged (the backend shifts per-group offsets) and leave the `// NUM_CONSUMER_GROUPS` unconditional (degenerates to `// 1`). Never subdivide on pingpong consumers — each group owns a distinct tile. Either mistake is a SILENT correctness regression, so apply at the moment cooperative groups turn on.

## Zero-Init TMA-Stored Trailing Tiles

TMA stores drop OOB cells silently: on a non-multiple-of-`BLOCK` dim, masked cells are NEVER WRITTEN, so `torch.empty_like` output holds run-to-run nondeterministic garbage that trips byte-comparison gates. Allocate with `torch.zeros_like` plus an inline comment (future maintainers will try to "optimize" it back), costing one small `cudaMemset`. Apply only when an output dim is a non-multiple of `BLOCK` under a byte-comparison gate — never blanket-zero power-of-2 kernels. For load-side OOB (zero/NaN fill, reduction fixup), see `hopper-tma-boundary-handling.md`.

## Dispatch Host Vs Device Descriptors Polymorphically

Serve host-TMA (autotune fast path) and device-TMA (warp-spec/dynamic-shape path) from one kernel with a module-scope helper that `isinstance`-checks once and REBINDS:

```python
@triton.jit
def _maybe_make_tensor_desc(d, shape, strides, block_shape):
    return d if isinstance(d, tl.tensor_descriptor) else tl.make_tensor_descriptor(d, shape, strides, block_shape)

desc = _maybe_make_tensor_desc(desc, [LEAD * M, N], [N, 1], [BLOCK, N])
```

The check is constexpr-resolved with the dead branch DCE'd; pass shape args separately (not bundled) for constexpr propagation. Calling without rebinding leaves the raw pointer in scope and `.load` fails. The device branch needs an allocator configured by the application for descriptor scratch, explicit `desc_ptr=` slots included, while the host branch needs none for the descriptor itself; a library launcher shouldn't install one either way. Host launch also needs a capability branch (raw tensor on Hopper warp-spec). Test BOTH branches. TLX kernels have no equivalent — select host vs device TMA at template-generation time.

## Avoid The Descriptor Failure Modes

- Rank-3+ host descriptor or per-leading-index descriptor array: collapse to ONE flat 2D descriptor with offset decode.
- Swapped `shape`/`strides` for orientation: use natural shape plus register transpose.
- Fp8 operand that isn't K-major in memory: register transpose and an unpipelined load — fix the real layout.
- Hardcoded `block_shape` under autotune: use the `pre_hook` plus `[1, 1]` placeholder.
- Forgotten `// NUM_CONSUMER_GROUPS` on the cooperated axis, or subdividing the orthogonal axis: silent half-tile corruption.
- `empty_like` TMA-stored output on trailing tiles: nondeterministic OOB bytes.
- `int32` offset math at large element counts: cast to `int64` before multiplying.

## Validate The Descriptors

Verify correctness at the kernel's standard dtype tolerance across dtypes, autotune configs (every `BLOCK` the hook rebinds), cooperative group counts, non-multiple-of-`BLOCK` trailing shapes, and repeated launches (nondeterminism check). Confirm both polymorphic branches launch, and promote only on a stable end-to-end result with no silent half-tile or trailing-tile corruption.
