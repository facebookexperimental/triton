"""TorchTLX ``mm`` through the gfx950 Inductor templates."""

from __future__ import annotations

import functools

from triton.language.extra.tlx.inductor import torch_callable

mm = functools.partial(torch_callable.run, "mm")
ref = functools.partial(torch_callable.ref, "mm")
