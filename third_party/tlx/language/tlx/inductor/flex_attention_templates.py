import os

import torch

from torch._inductor.kernel.flex.common import load_flex_template
from torch._inductor.kernel.flex.flex_attention import flex_attention_grid
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate

from .mm_templates import load_tlx_template
from ..hw.target import current_target


def _make_flex_template(name, source, grid=flex_attention_grid):
    # always_freeze_layout is a newer-torch TritonTemplate kwarg; drop it on
    # torch versions that don't accept it so the module still imports.
    try:
        return TritonTemplate(name=name, grid=grid, source=source,
                              always_freeze_layout=True)
    except TypeError:
        return TritonTemplate(name=name, grid=grid, source=source)


blackwell_flex_attention_template = _make_flex_template(
    "tlx_blackwell_flex_attention_ws",
    load_tlx_template("blackwell_flex_attention") + load_flex_template("utilities"),
)

# MI350X/gfx950 flex-attention: single-task MFMA + LDS async_load body (no warp
# specialization / TMEM / TMA). Shares the flex scaffolding + utilities. Named
# for the arch it was tuned on, as blackwell_* above is; see _AMD_FLEX_ARCHES
# for where it is actually offered.
gfx950_flex_attention_template = _make_flex_template(
    "tlx_gfx950_flex_attention",
    load_tlx_template("gfx950_flex_attention") + load_flex_template("utilities"),
)

gfx1250_flex_attention_template = _make_flex_template(
    "tlx_gfx1250_flex_attention",
    load_tlx_template("gfx1250_flex_attention") + load_flex_template("utilities"),
)


@SymbolicGridFn
def sm90_flex_attention_bwd_grid(batch_size, q_heads, num_queries, d_model, kv_heads, num_key_value, meta):
    """One CTA per (batch, head) row."""
    del q_heads, num_queries, d_model, num_key_value, meta
    return (batch_size * kv_heads, 1, 1)


sm90_flex_attention_backward_template = _make_flex_template(
    "tlx_sm90_flex_attention_bwd",
    load_tlx_template("sm90_flex_attention_bwd") + load_flex_template("utilities"),
    grid=sm90_flex_attention_bwd_grid,
)


# gfx942 still needs its own template; gfx1250 uses a separate forward template.
_AMD_FLEX_ARCHES = frozenset({"gfx950"})


@SymbolicGridFn
def gfx950_flex_attention_bwd_grid(
    batch_size,
    q_heads,
    num_queries,
    d_model,
    kv_heads,
    num_key_value,
    meta,
    *,
    cdiv,
):
    del d_model
    return (
        cdiv(num_queries, meta["BLOCK_M2"]) * (q_heads // kv_heads)
        + cdiv(num_key_value, meta["BLOCK_N1"]),
        batch_size,
        kv_heads,
    )


gfx950_flex_attention_backward_template = _make_flex_template(
    "tlx_gfx950_flex_attention_bwd",
    load_tlx_template("gfx950_flex_attention_bwd")
    + load_flex_template("utilities"),
    grid=gfx950_flex_attention_bwd_grid,
)


def _use_amd_flex_template() -> bool:
    """True where the AMD flex-attention template applies."""
    return current_target().key in _AMD_FLEX_ARCHES


def append_tlx_flex(
    choices,
    configs,
    input_nodes,
    subgraphs,
    layout,
    original_kernel_options,
    sparse_q_block_size,
    sparse_kv_block_size,
):
    """Add TLX forward flex-attention template choices to ``choices``.

    Selects the gfx950, gfx1250, or NVIDIA template for the current target.

    Gated by ``config.triton.tlx_mode``:
      - None (disabled): no-op.
      - "allow":   add TLX candidates alongside the standard template.
      - "force":   drop the standard choices and use only TLX.

    The standard nine-node forward input list is:
    (query, key, value, logsumexp, max_scores, kv_num_blocks, kv_indices,
    full_kv_num_blocks, full_kv_indices).
    """
    from torch._inductor import config

    if config.triton.tlx_mode is None:
        return choices

    if len(input_nodes) != 9:
        return choices

    force_tlx = config.triton.tlx_mode == "force"
    tlx_choices = [] if force_tlx else choices

    query, logsumexp, max_scores = input_nodes[0], input_nodes[3], input_nodes[4]
    mutated_inputs = [logsumexp, max_scores]

    if current_target().is_gfx1250:
        appender = _append_tlx_flex_gfx1250
    else:
        appender = _append_tlx_flex_amd if _use_amd_flex_template() else _append_tlx_flex_nvidia
    appender(
        tlx_choices, configs, input_nodes, subgraphs, layout,
        original_kernel_options, sparse_q_block_size, sparse_kv_block_size,
        query, mutated_inputs,
    )
    if force_tlx and tlx_choices:
        choices.clear()
        choices.extend(tlx_choices)
    return choices


def append_tlx_flex_backward(
    choices,
    configs,
    input_nodes,
    subgraphs,
    layout,
    original_kernel_options,
    sparse_q_block_size,
    sparse_kv_block_size,
    *,
    mutated_inputs,
):
    """Add TLX backward flex-attention template choices to ``choices``."""
    from torch._inductor import config

    if config.triton.tlx_mode is None or mutated_inputs is None:
        return choices

    if not _is_backward_payload(input_nodes, subgraphs):
        return choices

    if original_kernel_options.get("TLX_KV_SUM") or sm90_flex_bwd_eligible(
        *input_nodes[:3], input_nodes[5], original_kernel_options,
        sparse_q_block_size, sparse_kv_block_size, len(mutated_inputs),
    ):
        _append_sm90_flex_backward(
            choices, input_nodes, subgraphs, layout, original_kernel_options, mutated_inputs,
        )
    elif _is_eligible_amd_flex_bwd(input_nodes):
        _append_tlx_flex_amd_backward(
            choices,
            configs,
            input_nodes,
            subgraphs,
            layout,
            original_kernel_options,
            sparse_q_block_size,
            sparse_kv_block_size,
            mutated_inputs,
        )
    return choices


def _blackwell_flex_fwd_eligible(query, key, value) -> bool:
    """Forward calls the Blackwell template covers.

    The template allocates TMEM, sizes its TMA loads for 2-byte q/k/v, and always
    loads through TMA, so it needs the alignment stock flex checks with
    ``can_use_tma`` before choosing TMA.
    """
    from torch._inductor.utils import can_use_tma

    if not current_target().is_blackwell:
        return False
    dtype = query.get_dtype()
    if dtype not in (torch.bfloat16, torch.float16) or key.get_dtype() != dtype or value.get_dtype() != dtype:
        return False
    return can_use_tma(query, key, value)


def _flex_fwd_base_configs(configs):
    """The stock autotune configs, then any of ``configs`` not among them.

    max_autotune only widens the stock list, so this base list is the same with it
    on or off.
    """
    from torch._inductor.virtualized import V

    autotune = list(getattr(V.choices.get_config_heuristics("cuda"), "flex_attn_fwd_autotune_configs", ()))
    return autotune + [conf for conf in configs if conf not in autotune]


def _append_tlx_flex_nvidia(
    choices,
    configs,
    input_nodes,
    subgraphs,
    layout,
    original_kernel_options,
    sparse_q_block_size,
    sparse_kv_block_size,
    query,
    mutated_inputs,
):
    """Append Blackwell flex-attention candidates: 4-task WS, 1 or 2 MMA groups.

    One candidate per base config. BLOCK_M >= 128 splits across two MMA groups;
    BLOCK_M == 64 runs as one group, the tcgen05 MMA minimum (M >= 64). Smaller
    BLOCK_M, or a tile that does not divide the sparse block size, yields no
    candidate. A static query length <= 64 caps BLOCK_M at 64, since rows past
    the query of a larger tile are padding. fwd_BLOCK_M / fwd_BLOCK_N kernel
    options take precedence over the base config, as for the stock template.
    """
    import sympy

    if not _blackwell_flex_fwd_eligible(*input_nodes[:3]):
        return

    configs = _flex_fwd_base_configs(configs)
    num_sms = current_target().num_sms

    def tlx_options():
        opts = original_kernel_options.copy()
        for k in list(opts.keys()):
            if k.startswith("fwd_"):
                opts[k[4:]] = opts.pop(k)
            elif k.startswith("bwd_"):
                opts.pop(k)
        opts["USE_TMA"] = True
        opts["NUM_SMS"] = num_sms
        opts.setdefault("SPARSE_Q_BLOCK_SIZE", sparse_q_block_size)
        opts.setdefault("SPARSE_KV_BLOCK_SIZE", sparse_kv_block_size)
        return opts

    def append(opts):
        blackwell_flex_attention_template.maybe_append_choice(
            choices=choices,
            input_nodes=input_nodes,
            layout=layout,
            subgraphs=subgraphs,
            mutated_inputs=mutated_inputs,
            call_sizes=query.get_size(),
            **opts,
        )

    MIN_MMA_M = 64
    q_len = query.get_size()[2]
    short_q = isinstance(q_len, (int, sympy.Integer)) and q_len <= MIN_MMA_M
    seen = set()
    for conf in configs:
        opts = tlx_options()
        block_m = opts.setdefault("BLOCK_M", min(conf.block_m, MIN_MMA_M) if short_q else conf.block_m)
        block_n = opts.setdefault("BLOCK_N", conf.block_n)
        if block_m < MIN_MMA_M or opts["SPARSE_Q_BLOCK_SIZE"] % block_m or opts["SPARSE_KV_BLOCK_SIZE"] % block_n:
            continue
        # Capping BLOCK_M and pinning num_stages can make base configs identical.
        key = (block_m, block_n, conf.num_warps)
        if key in seen:
            continue
        seen.add(key)
        opts["num_warps"] = conf.num_warps
        # TLX is hand-pipelined; disable Triton software pipelining.
        opts["num_stages"] = 1
        opts["NUM_MMA_GROUPS"] = 1 if block_m < 2 * MIN_MMA_M else 2
        append(opts)


def _is_backward_payload(input_nodes, subgraphs):
    """Recognize the stock FlexAttention backward template payload."""
    return len(input_nodes) == 16 and len(subgraphs) == 4


def _is_eligible_amd_flex_bwd(input_nodes):
    """Whether the conservative first gfx950 backward contract applies."""
    if len(input_nodes) != 16:
        return False
    query, key, value = input_nodes[:3]
    if not _use_amd_flex_template():
        return False
    try:
        dtype = query.get_dtype()
        head_dims = tuple(node.get_size()[-1] for node in (query, key, value))
        return (
            dtype == torch.bfloat16
            and key.get_dtype() == dtype
            and value.get_dtype() == dtype
            and head_dims[0] in (64, 128)
            and head_dims[0] == head_dims[1] == head_dims[2]
        )
    except (AttributeError, IndexError, TypeError):
        return False


def _append_tlx_flex_amd_backward(
    choices,
    configs,
    input_nodes,
    subgraphs,
    layout,
    original_kernel_options,
    sparse_q_block_size,
    sparse_kv_block_size,
    mutated_inputs,
):
    """Append mask-aware gfx950 FlexAttention backward candidates."""
    template = gfx950_flex_attention_backward_template
    # Captured score_mod gradients can mutate buffers beyond DQ and DV, so the
    # caller must provide the complete mutation contract.
    if template is None or not configs or mutated_inputs is None:
        return

    from torch._inductor import config

    query, key = input_nodes[0], input_nodes[1]

    opts = original_kernel_options.copy()
    for name in list(opts):
        if name.startswith("bwd_"):
            opts[name[4:]] = opts.pop(name)
        elif name.startswith("fwd_"):
            opts.pop(name)
    opts.pop("TLX_FUSED_KV_DQ", None)
    opts.pop("FUSED_KV_DQ", None)
    opts.pop("DQ_IS_ZEROED", None)

    opts.setdefault("BLOCK_M1", 32)
    opts.setdefault("BLOCK_N1", 128)
    opts.setdefault("BLOCK_M2", 128)
    opts.setdefault("BLOCK_N2", 32)
    opts.setdefault("num_warps", 4)
    opts.setdefault("SPARSE_Q_BLOCK_SIZE", sparse_q_block_size)
    opts.setdefault("SPARSE_KV_BLOCK_SIZE", sparse_kv_block_size)
    try:
        block_m1 = int(opts["BLOCK_M1"])
        block_n1 = int(opts["BLOCK_N1"])
        block_m2 = int(opts["BLOCK_M2"])
        block_n2 = int(opts["BLOCK_N2"])
        num_warps = int(opts["num_warps"])
        effective_sparse_q = int(opts["SPARSE_Q_BLOCK_SIZE"])
        effective_sparse_kv = int(opts["SPARSE_KV_BLOCK_SIZE"])
    except (KeyError, TypeError, ValueError):
        return
    if not (
        (block_m1, block_n1, block_m2, block_n2) == (32, 128, 128, 32)
        and num_warps == 4
        and effective_sparse_q > 0
        and effective_sparse_kv > 0
        and effective_sparse_kv % block_n1 == 0
        and effective_sparse_q % block_m1 == 0
        and effective_sparse_kv % block_n2 == 0
        and effective_sparse_q % block_m2 == 0
    ):
        return

    opts["USE_TMA"] = False
    opts["num_warps"] = num_warps
    # The TLX body hand-pipelines its LDS loads and therefore uses one Triton
    # stage independently of the stock Inductor candidate.
    opts["num_stages"] = 1
    opts["matrix_instr_nonkdim"] = 16
    opts["kpack"] = 1
    opts["waves_per_eu"] = 0

    tlx_choices = []
    template.maybe_append_choice(
        choices=tlx_choices,
        input_nodes=input_nodes,
        layout=layout,
        subgraphs=subgraphs,
        mutated_inputs=mutated_inputs,
        call_sizes=query.get_size() + key.get_size()[1:3],
        **opts,
    )

    if tlx_choices:
        if config.triton.tlx_mode == "force":
            choices.clear()
        choices.extend(tlx_choices)


# Default-off gfx950 forward changes whose numerics differ from the default
# choices; enabling one needs code-owner approval.
_NONBITWISE_FLAGS = ("FAST_SOFTMAX", "EXTRA_TILES", "PINGPONG")


def _nonbitwise(change):
    """Whether TLX_OPS_NONBITWISE_TORCHTLX_FLEX_<change>=1, read at call time."""
    return os.environ.get(f"TLX_OPS_NONBITWISE_TORCHTLX_FLEX_{change}", "0") == "1"


def _key_on_nonbitwise_flags(details_cls) -> None:
    """Record the enabled flags on every new ``details_cls`` (a cache-key details class)."""
    if getattr(details_cls, "_tlx_flex_nonbitwise", False):
        return
    original_init = details_cls.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        enabled = tuple(name for name in _NONBITWISE_FLAGS if _nonbitwise(name))
        if enabled:
            self.tlx_flex_nonbitwise = enabled

    details_cls.__init__ = init
    details_cls._tlx_flex_nonbitwise = True


def register_flex_nonbitwise_cache_key() -> None:
    """Key FX/AOTAutograd caches on the enabled flags; with all flags off the key is unchanged."""
    from torch._inductor.codecache import FxGraphHashDetails

    _key_on_nonbitwise_flags(FxGraphHashDetails)


def _score_mod_is_identity(subgraphs) -> bool:
    """Whether the forward score_mod returns its score input unchanged."""
    from torch._inductor.ir import ComputedBuffer, InputBuffer

    if not subgraphs or not isinstance(subgraphs[0], ComputedBuffer):
        return False
    data = subgraphs[0].data
    return isinstance(data, InputBuffer) and data.get_name() == "score"


def _static_kv_len(input_nodes):
    """The key sequence length when it is static, else None."""
    import sympy

    try:
        kv_len = input_nodes[1].get_size()[2]
    except (AttributeError, IndexError, TypeError):
        return None
    return int(kv_len) if isinstance(kv_len, (int, sympy.Integer)) else None


def _append_tlx_flex_amd(
    choices,
    configs,
    input_nodes,
    subgraphs,
    layout,
    original_kernel_options,
    sparse_q_block_size,
    sparse_kv_block_size,
    query,
    mutated_inputs,
):
    """Append the offline gfx950 forward choices, then stock-derived tiles."""
    if not configs:
        return
    base = original_kernel_options.copy()
    for name in list(base):
        if name.startswith("fwd_"):
            base[name[4:]] = base.pop(name)
        elif name.startswith("bwd_"):
            base.pop(name)
    base["USE_TMA"] = False
    base.setdefault("SPARSE_Q_BLOCK_SIZE", sparse_q_block_size)
    base.setdefault("SPARSE_KV_BLOCK_SIZE", sparse_kv_block_size)

    head_dim = max(
        base.get("QK_HEAD_DIM_ROUNDED", query.get_size()[-1]),
        base.get("V_HEAD_DIM_ROUNDED", query.get_size()[-1]),
    )
    # Tuned offline at bf16 D<=128; wider heads stay on stock until measured.
    if head_dim > 128:
        return
    # Lazy softmax frame, exp2 through one FMA, and (identity score_mod) SM_SCALE
    # folded into that FMA: faster, but rounds differently from the exact softmax.
    fast_softmax = _nonbitwise("FAST_SOFTMAX")
    base["SCORE_MOD_IS_IDENTITY"] = fast_softmax and _score_mod_is_identity(subgraphs)
    base["EXP2_FMA"] = fast_softmax

    def fit(tile, sparse_size):
        while tile >= 16 and (sparse_size < tile or sparse_size % tile):
            tile //= 2
        return tile if tile >= 16 else None

    def append(block_m, block_n, pipelined=True, **knobs):
        opts = base.copy()
        opts.update(BLOCK_M=block_m, BLOCK_N=block_n, num_stages=1, PIPELINED=pipelined, **knobs)
        # MFMA_NONKDIM marks a tile whose warps each own one instruction-high
        # row band; the template pins Q to that MFMA layout.
        nonkdim = knobs.get("matrix_instr_nonkdim", 0)
        if not pipelined or nonkdim not in (16, 32) or block_m != nonkdim * knobs["num_warps"]:
            nonkdim = 0
        opts["MFMA_NONKDIM"] = nonkdim
        opts["LAZY_RESCALE_THRESHOLD"] = 8.0 if nonkdim and fast_softmax else 0.0
        # Eight warps form two groups whose waves share each SIMD: ping-pong them.
        opts["PINGPONG"] = bool(nonkdim) and knobs["num_warps"] == 8 and _nonbitwise("PINGPONG")
        gfx950_flex_attention_template.maybe_append_choice(
            choices=choices,
            input_nodes=input_nodes,
            layout=layout,
            subgraphs=subgraphs,
            mutated_inputs=mutated_inputs,
            call_sizes=query.get_size(),
            **opts,
        )

    sparse_q, sparse_kv = base["SPARSE_Q_BLOCK_SIZE"], base["SPARSE_KV_BLOCK_SIZE"]
    block_m = fit(128, sparse_q)
    block_n = fit(64, sparse_kv)
    kv_len = _static_kv_len(input_nodes)
    # Up to two KV tiles the pipelined loop has no steady state, and its
    # choices land within a few percent of each other in autotuning while
    # differing by up to 25% under CUDA-graph replay: keep the previous loop
    # and choices.
    if kv_len is not None and kv_len <= 256:
        if block_m and block_n:
            append(block_m, block_n, pipelined=False, num_warps=4, waves_per_eu=0,
                   matrix_instr_nonkdim=min(32, block_m, block_n), kpack=1)
        for conf in _flex_fwd_base_configs(configs):
            if (fit(conf.block_m, sparse_q) == conf.block_m
                    and fit(conf.block_n, sparse_kv) == conf.block_n):
                append(conf.block_m, conf.block_n, pipelined=False, num_warps=min(8, max(1, conf.block_m // 32)))
        return
    if block_m and block_n:
        nonkdim = min(32, block_m, block_n)
        # Two waves per SIMD keep one wave's softmax under the other's MFMAs.
        for waves_per_eu in (2, 0):
            append(block_m, block_n, num_warps=4, waves_per_eu=waves_per_eu, matrix_instr_nonkdim=nonkdim, kpack=1)
        if block_m == 128 and block_n == 64 and _nonbitwise("EXTRA_TILES"):
            if fit(256, sparse_q) == 256:
                # Sparse query blocks of 256+ rows (no block mask: one block
                # spans the sequence) allow 8-wave tiles that share each K/V
                # copy between two waves per SIMD.
                for waves_per_eu in (2, 0):
                    append(256, 64, num_warps=8, waves_per_eu=waves_per_eu, matrix_instr_nonkdim=32, kpack=1)
            # Short sequences: twice the workgroups.
            append(64, 64, num_warps=4, waves_per_eu=2, matrix_instr_nonkdim=16, kpack=1)
    for conf in _flex_fwd_base_configs(configs):
        if (fit(conf.block_m, sparse_q) == conf.block_m
                and fit(conf.block_n, sparse_kv) == conf.block_n):
            append(conf.block_m, conf.block_n, num_warps=min(8, max(1, conf.block_m // 32)))


def _gfx1250_fixed_reference_eligible(subgraphs):
    from torch._inductor.ir import ComputedBuffer, InputBuffer
    from torch._inductor.lowering import get_constant_value

    if len(subgraphs) != 2 or not all(isinstance(graph, ComputedBuffer) for graph in subgraphs):
        return False
    score, mask = subgraphs
    if not isinstance(score.data, InputBuffer) or score.data.get_name() != "score":
        return False
    constant = get_constant_value(mask.data)
    return constant is not None and constant.value is True


def _append_tlx_flex_gfx1250(choices, configs, input_nodes, subgraphs, layout, original_kernel_options,
                             sparse_q_block_size, sparse_kv_block_size, query, mutated_inputs):
    import sympy
    import triton
    from torch._inductor import config
    from torch._inductor.virtualized import V
    from triton.tlx.ops.kernels.flash_attn.gfx1250 import _CONFIGS, heuristic_config

    tensors = input_nodes[:3]
    if any(t.get_dtype() not in (torch.float16, torch.bfloat16) for t in tensors):
        return
    if any(t.get_dtype() != query.get_dtype() or t.get_size()[-1] != 128 or t.get_stride()[-1] != 1 for t in tensors):
        return
    if any(not V.graph.sizevars.statically_known_gt(stride, 0) for t in tensors for stride in t.get_stride()):
        return
    base = original_kernel_options.copy()
    for name in list(base):
        if name.startswith("fwd_"):
            base[name[4:]] = base.pop(name)
        elif name.startswith("bwd_"):
            base.pop(name)
    base.update(USE_TMA=False, SPARSE_Q_BLOCK_SIZE=sparse_q_block_size, SPARSE_KV_BLOCK_SIZE=sparse_kv_block_size)
    batch, heads, sq, _ = query.get_size()
    sk = input_nodes[1].get_size()[2]
    static_shape = all(isinstance(size, (int, sympy.Integer)) for size in (batch, heads, sq, sk))
    base["USE_FIXED_REFERENCE"] = (isinstance(sk, (int, sympy.Integer)) and sk >= 512
                                   and _gfx1250_fixed_reference_eligible(subgraphs))
    if static_shape:
        hints = tuple(map(int, (batch, heads, sq, sk)))
    else:
        sizevars = V.graph.sizevars
        hint = getattr(sizevars, "optimization_hint", None) or sizevars.size_hint
        hints = tuple(hint(size, fallback=1) for size in (batch, heads, sq, sk))
    preferred = heuristic_config(*hints, current_target().num_cus)
    candidates = [preferred, *_CONFIGS] if config.max_autotune else [preferred]
    seen = set()
    for candidate in candidates:
        block_m = base.get("BLOCK_M", candidate.kwargs["BLOCK_M"])
        block_n = base.get("BLOCK_N", candidate.kwargs["BLOCK_N"])
        if block_m not in (32, 64, 128, 256) or block_n not in (32, 64, 128):
            continue
        while "BLOCK_M" not in base and block_m >= 32 and sparse_q_block_size % block_m:
            block_m //= 2
        while "BLOCK_N" not in base and block_n >= 32 and sparse_kv_block_size % block_n:
            block_n //= 2
        if min(block_m, block_n, sparse_q_block_size, sparse_kv_block_size) < 32:
            continue
        if sparse_q_block_size % block_m or sparse_kv_block_size % block_n or (block_m, block_n) in seen:
            continue
        if static_shape and "BLOCK_M" not in base and block_m > max(32, triton.next_power_of_2(int(sq))):
            continue
        seen.add((block_m, block_n))
        opts = dict(base, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=2 if block_m == 32 else 4, num_stages=1,
                    waves_per_eu=1)
        gfx1250_flex_attention_template.maybe_append_choice(choices=choices, input_nodes=input_nodes, layout=layout,
                                                            subgraphs=subgraphs, mutated_inputs=mutated_inputs,
                                                            call_sizes=query.get_size(), **opts)


_SM90_HEAD_DIMS = (64, 80, 96, 128)


def _same_tensor(a, b) -> bool:
    return (
        a.get_name() == b.get_name()
        and a.get_size() == b.get_size()
        and a.get_stride() == b.get_stride()
        and a.get_layout().offset == b.get_layout().offset
    )


# (BLOCK_N, NUM_KV_BUFFERS) for the sm90 backward template.
_SM90_BWD_CONFIGS = ((64, 2), (64, 3), (128, 2))
_SM90_BWD_MAX_Q_LEN = 64


def sm90_flex_bwd_eligible(
    query, key, value, grad_out, opts, sparse_q_block_size, sparse_kv_block_size, num_mutated_inputs=2
) -> bool:
    """Backward calls the sm90 template covers.

    Shared with sdpa_to_flex, which may only request TLX_KV_SUM when this holds.
    """
    import sympy
    from torch._inductor import config
    from torch._inductor.utils import can_use_tma
    from torch._inductor.virtualized import V

    if config.triton.tlx_mode is None or not current_target().is_hopper:
        return False
    if query.get_dtype() not in (torch.bfloat16, torch.float16):
        return False
    if opts.get("PRESCALE_QK") or not opts.get("WRITE_DQ", True) or num_mutated_inputs != 2:
        return False
    sizevars = V.graph.sizevars
    q_size, k_size, v_size = query.get_size(), key.get_size(), value.get_size()
    if not all(sizevars.statically_known_equals(a, b) for a, b in zip(q_size[:2], k_size[:2])):
        return False
    if list(k_size) != list(v_size) or q_size[-1] != k_size[-1]:
        return False
    if sizevars.guard_int(q_size[-1]) not in _SM90_HEAD_DIMS:
        return False
    q_len, kv_len = q_size[2], k_size[2]
    if not (
        sizevars.guard_or_false(sympy.Le(q_len, _SM90_BWD_MAX_Q_LEN))
        and sizevars.guard_or_false(sympy.Ge(sparse_q_block_size, q_len))
        and sizevars.guard_or_false(sympy.Ge(sparse_kv_block_size, kv_len))
    ):
        return False
    tensors = (query, key, value, grad_out)
    heads = q_size[1]
    if not sizevars.statically_known_equals(heads, 1) and not all(
        sizevars.statically_known_equals(t.get_stride()[0], heads * t.get_stride()[1]) for t in tensors
    ):
        return False
    return can_use_tma(*tensors)


def _append_sm90_flex_backward(choices, input_nodes, subgraphs, layout, original_kernel_options, mutated_inputs):
    """Under TLX_KV_SUM the stock choices compute a different dK, so only TLX remains."""
    from torch._inductor import config
    from torch._inductor.runtime.runtime_utils import next_power_of_2
    from torch._inductor.virtualized import V

    query = input_nodes[0]
    opts = {k: v for k, v in original_kernel_options.items() if not k.startswith("fwd_")}
    for k in [k for k in opts if k.startswith("bwd_")]:
        opts[k[4:]] = opts.pop(k)
    q_len = query.get_size()[2]

    opts.update(
        TLX_KV_SUM=bool(original_kernel_options.get("TLX_KV_SUM")),
        SHARED_KV=_same_tensor(input_nodes[1], input_nodes[2]),
        BLOCK_Q=max(32, next_power_of_2(V.graph.sizevars.optimization_hint(q_len))),
        USE_TMA=True,
        num_warps=4,
        # TLX is hand-pipelined; disable Triton software pipelining.
        num_stages=1,
    )
    tlx_choices = []
    for block_n, num_buffers in _SM90_BWD_CONFIGS:
        opts.update(BLOCK_N=block_n, NUM_KV_BUFFERS=num_buffers)
        sm90_flex_attention_backward_template.maybe_append_choice(
            choices=tlx_choices,
            input_nodes=input_nodes,
            layout=layout,
            subgraphs=subgraphs,
            mutated_inputs=mutated_inputs,
            call_sizes=query.get_size() + input_nodes[1].get_size()[1:3],
            **opts,
        )
    if opts["TLX_KV_SUM"]:
        if not tlx_choices:
            raise RuntimeError(
                f"sdpa_to_flex KV sum: the sm90 TLX flex backward template produced no choice for "
                f"query {list(query.get_size())}, key {list(input_nodes[1].get_size())}, "
                f"dtype {query.get_dtype()}; set TORCHINDUCTOR_TLX_SDPA_TO_FLEX=0 to keep FA2"
            )
        choices.clear()
    elif config.triton.tlx_mode == "force" and tlx_choices:
        choices.clear()
    choices.extend(tlx_choices)
