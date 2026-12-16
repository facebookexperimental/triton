"""TorchTLX ``addmm`` through the gfx950 Inductor templates."""

from __future__ import annotations

import functools

from triton.language.extra.tlx.inductor import torch_callable

addmm = functools.partial(torch_callable.run, "addmm")
ref = functools.partial(torch_callable.ref, "addmm")
