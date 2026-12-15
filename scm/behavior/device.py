"""Where the behaviour formulas are fitted: a CUDA GPU when one is available, else the CPU.

The fits run in PyTorch with float64 tensors, so the same code serves both devices; only the
speed changes. `None` or "auto" picks CUDA when PyTorch sees a GPU.
"""

from __future__ import annotations

import torch

DTYPE = torch.float64


def resolve(device: str | torch.device | None = None) -> torch.device:
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def tensor(a, device: torch.device, dtype=DTYPE) -> torch.Tensor:
    return torch.as_tensor(a, dtype=dtype, device=device)
