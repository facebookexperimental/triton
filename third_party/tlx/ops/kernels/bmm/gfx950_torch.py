"""TorchTLX ``bmm`` through the gfx950 Inductor templates."""

from __future__ import annotations

import functools

from triton.language.extra.tlx.inductor import torch_callable

bmm = functools.partial(torch_callable.run, "bmm")
ref = functools.partial(torch_callable.ref, "bmm")
