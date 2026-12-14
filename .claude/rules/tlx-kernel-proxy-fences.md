---
globs:
  - "third_party/tlx/ops/kernels/**"
  - "third_party/tlx/tutorials/**"
---

# TLX kernels: when to write `tlx.fence("async_shared")`

For each handoff on the same shared-memory bytes:

| Handoff | Default | `disable_nv_fence_insertion=True` (deprecated) | `disable_all_nv_fence_insertion=True` |
|----|----|----|----|
| `local_store`, then an `async_dot` or TMA store/reduce reads it, same task | No | No | Yes |
| `local_store`, then an `async_dot` or TMA store/reduce reads it, another task | No | Yes | Yes |
| `local_load`/`local_store`, then a TMA or bulk copy writes it, same task | No | No | Yes |
| `local_load`/`local_store`, then a TMA or bulk copy writes it, another task | No | Yes | Yes |
| An async op, then a generic access after waiting for its completion | No | No | No |

By default the compiler adds these fences, and skips any the kernel already wrote. It cannot when the copy's destination comes out of an `if`, from a loop that carries different allocations, or from a view of another CTA's buffer; fence those by hand. Before a multicast refill it inserts a cluster-scope fence; a reader's CTA-scope `tlx.fence("async_shared")` before its release arrive is cheaper and also enough.

A hand-written cross-task fence goes either before the reader's release arrive, or after the refiller's empty-barrier wait. Prefer whichever task is off the critical path, usually the producer.

Details: the "Proxy Fences Across Async Tasks" section of `third_party/tlx/doc/tlx_barriers.md`, and the `proxy-fence-insertion` skill.
