"""Named, existing grouped schedules shared by compilation and GPU runners."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GroupedPlan:
    name: str
    block_m: int
    block_n: int
    c_staging: int
    cross_tile: bool = True

    def launch_config(self, programs):
        return dict(BLOCK_SIZE_M=self.block_m, BLOCK_SIZE_N=self.block_n,
                    BLOCK_SIZE_K=128, GROUP_SIZE_M=4, NUM_BUFFERS=2,
                    C_STAGING_MODE=self.c_staging, CROSS_TILE_PREFETCH=self.cross_tile,
                    CLUSTER_SIZE=1, CLUSTER_MULTICAST=False, XCD_REMAP_MODE=2,
                    NUM_XCDS=8, XCD_CHUNK=2, L2_PREFETCH_DISTANCE=0,
                    NUM_SM=programs, num_warps=4, waves_per_eu=1)

    def kernel_constants(self, m, n, k, programs):
        tiles = ((m + self.block_m - 1) // self.block_m) * ((n + self.block_n - 1) // self.block_n)
        return dict(BLOCK_M=self.block_m, BLOCK_N=self.block_n, BLOCK_K=128,
                    GROUP_M=4, NUM_BUFFERS=2, L2_PREFETCH_DISTANCE=0,
                    C_STAGING_MODE=self.c_staging, CROSS_TILE_PREFETCH=self.cross_tile,
                    XCD_REMAP_MODE=2, NUM_XCDS=8, XCD_CHUNK=2, CLUSTER_SIZE=1,
                    CLUSTER_MULTICAST=False,
                    ALLOW_MN_TAILS=bool(m % self.block_m or n % self.block_n),
                    K=k, NUM_PROGRAMS=min(programs, tiles))

    def specializes_groups(self):
        # Match the existing reference wrapper's policy exactly.
        return self.cross_tile and self.block_m == self.block_n == 256

    def compiler_options(self, module):
        queue = module.grouped_gemm_enable_wmma_queuing(
            self.block_m, self.block_n, 2, self.c_staging, self.cross_tile)
        return dict(num_warps=4, waves_per_eu=1, enable_wmma_queuing=queue)


PLANS = {
    "baseline_256": GroupedPlan("baseline_256", 256, 256, 0),
    "small_128x256": GroupedPlan("small_128x256", 128, 256, 1),
}


def runtime_kernel(module, prepared):
    """Compile the exact prepared launch without dispatching a GPU kernel."""
    cfg = prepared[-2]
    keys = {"BLOCK_SIZE_M": "BLOCK_M", "BLOCK_SIZE_N": "BLOCK_N",
            "BLOCK_SIZE_K": "BLOCK_K", "GROUP_SIZE_M": "GROUP_M",
            "NUM_SM": "NUM_PROGRAMS"}
    constants = {keys.get(key, key): value for key, value in cfg.items()
                 if key not in ("num_warps", "waves_per_eu")}
    import triton.language as tl
    group = prepared[5]
    if cfg["CROSS_TILE_PREFETCH"] and cfg["BLOCK_SIZE_M"] == cfg["BLOCK_SIZE_N"] == 256:
        group = tl.constexpr(group)
    return module.grouped_gemm_tdm_list_kernel.warmup(
        *prepared[:5], group, grid=(cfg["NUM_SM"],), **constants,
        enable_wmma_queuing=module.grouped_gemm_enable_wmma_queuing(
            cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["NUM_BUFFERS"],
            cfg["C_STAGING_MODE"], cfg["CROSS_TILE_PREFETCH"]),
        num_warps=cfg["num_warps"], waves_per_eu=cfg["waves_per_eu"],
        ctas_per_cga=(cfg["CLUSTER_SIZE"], 1, 1))
