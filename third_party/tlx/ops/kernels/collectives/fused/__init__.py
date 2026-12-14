"""Collectives fused with the op that consumes their result: ``all_reduce_norm_residual_norm`` feeds the all-reduced
branch into the residual-stream boundary of ``norm_residual_norm``, ``moe_finalize_sharded`` exchanges the per-slot sums
of squares of column-sharded expert outputs inside the MoE finalize, ``moe_mxfp4_mids_all_gather`` places the
tensor-parallel experts' MXFP4 intermediate straight into the second expert GEMM's layout,
``tpmoe_mxfp4`` runs the whole decode MoE block of tensor-parallel MXFP4 experts in one persistent
launch, and ``mm_all_reduce_norm_residual_norm`` runs a row-parallel projection, its all-reduce and the boundary in
one launch."""
