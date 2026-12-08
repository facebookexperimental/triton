"""Constants of the ``muse_decode_layer`` kernel: model dimensions (from ``_plan.DIMS``), the push-plane layout, the
flag regions, the placement of row-sized stages and the weight ring."""

import triton.language as tl

from ._plan import ATT_SPLITS as _ATT_SPLITS
from ._plan import DIMS

# Model dimensions of one TP4 rank (``_plan.DIMS``).
H = tl.constexpr(DIMS.hidden)
HQ = tl.constexpr(DIMS.q_heads)
HK = tl.constexpr(DIMS.kv_heads)
D = tl.constexpr(DIMS.head_dim)
NQKV = tl.constexpr(DIMS.qkv_rows)
QD = tl.constexpr(DIMS.q_width)
GATE_OFF = tl.constexpr(DIMS.gate_offset)
TOPK = tl.constexpr(DIMS.top_k)
HP = tl.constexpr(DIMS.pooled)
PSL = tl.constexpr(DIMS.pool_rows)
USL = tl.constexpr(DIMS.unpool_rows)
PAGE = tl.constexpr(DIMS.page)
WINDOW = DIMS.window
TMAX = tl.constexpr(DIMS.max_rows)
# Push plane rows (32-bit words per row of each exchange).
X1W = tl.constexpr(DIMS.hidden // 2)
X2W = tl.constexpr(DIMS.pool_rows // 2)
X3W = tl.constexpr(DIMS.pooled // 2)
X4W = tl.constexpr(DIMS.unpool_rows // 2)
# Expert GEMM tiles: 128 weight rows x 512 K values (256 bytes of E2M1) per k-step, 8 K-steps for K = 4096.
BK = tl.constexpr(512)
KT = tl.constexpr(8)
NBN = tl.constexpr(8)
ATT_SPLITS = tl.constexpr(_ATT_SPLITS)
# Poison word (after the four exchanges' planes of a 4-rank plane): set on every rank by a cross-rank deadline.
POISON_OFF = tl.constexpr(2 * 4 * 8 * (4096 + 512 + 2048 + 1024))
# Expert-TP partial slot rows (_experts): [phase][source rank][64 slots][4096 BF16], after the poison words.
X3T_OFF = tl.constexpr(2 * 4 * 8 * (4096 + 512 + 2048 + 1024) + 16)
X3T_WORDS = 2 * 4 * 64 * 2048
# FFN boundary partial sums: [phase][source rank][TMAX rows][CB receiving chunks][16 tiles x 4 sums], after X3T.
X4S_OFF = tl.constexpr(2 * 4 * 8 * (4096 + 512 + 2048 + 1024) + 16 + X3T_WORDS)
X4S_WORDS = 2 * 4 * 8 * 8 * 64
# Flag regions (one int32 per producer task, holding the tag of the launch that last completed it).
F_QKV = tl.constexpr(0)
F_HEAD = tl.constexpr(144)
F_MERGE = tl.constexpr(176 + 1024)
F_POOL = tl.constexpr(1240)
F_TOPK = tl.constexpr(1368)
F_QUANT = tl.constexpr(1376)
F_EX1 = tl.constexpr(1384)
F_UNP = tl.constexpr(7600)
# Chunked boundaries: CB CTAs per row, each with H / CB columns and one sum-of-squares exchange.
CB = tl.constexpr(8)
CW = tl.constexpr(1024)
F_B1 = tl.constexpr(7728)
F_SS = tl.constexpr(7728 + 64)
F_OPP = tl.constexpr(7728 + 64 + 4 * 64)
F_COMBC = tl.constexpr(7728 + 64 + 4 * 64 + 64)  # [TMAX, CB] finalize chunks
F_SSX = tl.constexpr(7728 + 64 + 4 * 64 + 64 + 64)  # [TMAX, CB] finalize sum-of-squares chunks
F_RTRX = tl.constexpr(7728 + 64 + 4 * 64 + 64 + 64 + 64)  # router tasks (up to 128)
N_FLAGS = 7728 + 64 + 4 * 64 + 64 + 64 + 64 + 128
B_BND = tl.constexpr(128)
# Placement: task i of a stage runs on CTA (base + i) % G. Row-sized stages on the tail CTAs.
B_ROW = tl.constexpr(144)
B_POOL = tl.constexpr(64)
B_RTR = tl.constexpr(0)
# Quant rows on CTAs 128.. (their boundary-1 chunks end before the pooler), not behind the top-k rows on the B_ROW
# CTAs.
B_QNT = tl.constexpr(128)
B_UNP = tl.constexpr(16)
# The stage plan needs this many CTAs: the 144 qkvg tasks each issue their first ring loads before the
# programmatic-dependent-launch wait (one task per CTA), and a CTA holds at most one o_proj / pooler / router /
# unpooler task whose loads are hoisted ahead of other stages.
MIN_GRID = tl.constexpr(144)
TREE = tl.ReductionOrdering.INNER_TREE
# Weights are read once per call: stream them with an L2 evict-first policy, so they do not evict the kernel's code
# and the activations (the code is the same for every layer launch).
WEIGHT_EVICT = tl.constexpr("evict_first")
NUM_WARPS = 8
NUM_STAGES = tl.constexpr(4)
