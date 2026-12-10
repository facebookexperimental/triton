"""Intra-node all-to-all over xGMI peer pointers on gfx950: rank ``r`` pulls block ``r`` of every peer's input into
its output block ``p`` (``_pull``). Output blocks may sit at any 16-byte multiple of each other, so a caller can
receive straight into a row range of a larger tensor."""

from __future__ import annotations

import torch

from .._pull import pull


def all_to_all(x, workspace, out):
    if out is None:
        out = torch.empty_like(x)
    words = x[0].numel() * x.element_size() // 4
    if words:
        out_words = out.flatten(1).view(torch.int32)
        pull(workspace, out_words, words, workspace.rank * words, out_words.stride(0))
    return out
