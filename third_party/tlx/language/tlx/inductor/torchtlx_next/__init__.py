"""TorchTLX Next: compose ATen graphs into warp-specialized TLX kernels (prototype).

Views, one module each: ``semantic`` (logical dataflow), ``rewrite``
(semantic restructuring), ``tiling`` (tile/layout), ``storage``
(storage/lifetime), ``schedule`` (execution roles and channels). ``compose``
builds GEMM instances and derives a kernel's roles and channels, ``lower``
holds the policies that use it, ``emit`` renders them, ``strategy`` enumerates
legal plans, and ``api.compose`` ties it together. ``configs`` holds the
declarative policies and recipes the rest interprets. See DESIGN.md.
"""
