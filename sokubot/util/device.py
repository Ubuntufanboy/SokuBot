"""Default torch device for command-line scripts."""
from __future__ import annotations

import torch


def default_device() -> str:
    """`"cuda"` when a GPU is visible, else `"cpu"` -- the `--device` default every script spelled out inline."""
    return "cuda" if torch.cuda.is_available() else "cpu"
