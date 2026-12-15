"""Intra-node all-gather over xGMI peer pointers on gfx950: every rank pulls each peer's block (``_pull``)."""

from __future__ import annotations

import torch

from .._pull import pull


def all_gather(x, workspace, out):
    if out is None:
        out = x.new_empty((workspace.world * x.shape[0], *x.shape[1:]))
    words = x.numel() * x.element_size() // 4
    if words:
        pull(workspace, out.view(-1).view(torch.int32), words, workspace.offset(x) // 4, words)
    return out
