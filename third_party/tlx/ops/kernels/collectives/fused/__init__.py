"""Collectives fused with the op that consumes their result: ``all_reduce_norm_residual_norm`` feeds the all-reduced
branch into the residual-stream boundary of ``norm_residual_norm``, and ``moe_finalize_sharded`` exchanges the
per-slot sums of squares of column-sharded expert outputs inside the MoE finalize."""
