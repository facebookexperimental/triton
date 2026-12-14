---
globs:
  - "third_party/tlx/ops/**"
  - "python/test/unit/tlx_ops/**"
---

# tlx.ops: names and contracts

Full rules with examples: "Rules for adding or extending an op" in
`website/content/tlx-ops.md`. In short:

- One op name, one contract (math, inputs and outputs, numerics promise). Every
  `kernels/<op>/<arch>.py` implements it; narrower shape or dtype support goes in
  that entry's `OpSpec` and is rejected with `InvalidInput`.
- A different formula, precision, extra outputs or a different reference to
  match is a new op name, not a keyword argument. Never put a GPU architecture
  in a public name.
- Training with the same forward contract: pick the training kernel inside the
  arch module when an input requires grad (`flash_attn_mxfp8/gfx950_train.py`).
  Training that changes the math or outputs: a separate op.
- Caller-run backward of an existing op: `<op>_backward`; an `<op>_fwd` /
  `<op>_bwd` pair only when both halves are public. Companions keep the prefix:
  `<op>_workspace`, `<op>_launch`.
- An option is implemented by every arch of the op or declared with a
  `supports_<option>` field; unsupported means `UnsupportedOp`, never ignored.
  No option per numerics mode; yes/no options are bools.
- Errors: `InvalidInput`, `UnsupportedOp`, `UnsupportedBackward`. No silent
  fallback to another kernel or to PyTorch.
- Before extending an op, read all its arch files and check open diffs on the
  same `kernels/<op>/` directory.
- Docstring states the envelope, backward support, determinism and batch
  invariance.
