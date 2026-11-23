"""Control initialisations that keep per-tensor statistics of pretrained weights but
destroy their structure (signal check).

- meanvar: iid Normal(mean, std) per tensor (Transfusion, Raghu et al. 2019, arXiv 1902.07208).
- shuffle: random permutation of each tensor's entries.
- spectrum: same singular values, Haar-random singular vectors (ndim < 2: shuffle).
"""
from __future__ import annotations

from typing import Literal

import torch

Kind = Literal["meanvar", "spectrum", "shuffle"]


def _haar(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    """Haar-distributed (rows x cols) matrix with orthonormal columns (rows >= cols)."""
    g = torch.randn(rows, cols, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g)
    d = torch.diagonal(r)
    return q * torch.where(d < 0, -1.0, 1.0).to(q.dtype)


def _shuffle(p: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    flat = p.reshape(-1)
    return flat[torch.randperm(flat.numel(), generator=gen)].reshape(p.shape)


def _meanvar(p: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    if p.numel() == 1:
        return p.clone()
    x = p.float()
    z = torch.randn(p.shape, generator=gen, dtype=torch.float32)
    return (z * x.std(unbiased=False) + x.mean()).to(p.dtype)


def _spectrum(p: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    m = p.shape[0]
    w = p.reshape(m, -1).double()
    n = w.shape[1]
    s = torch.linalg.svdvals(w)
    k = min(m, n)
    u, v = _haar(m, k, gen), _haar(n, k, gen)
    return ((u * s) @ v.T).reshape(p.shape).to(p.dtype)


@torch.no_grad()
def apply_init_control(module: torch.nn.Module, kind: Kind, seed: int) -> dict:
    if kind not in ("meanvar", "spectrum", "shuffle"):
        raise ValueError(f"bad control kind {kind!r}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    n_tensors = n_matrices = 0
    for _, p in module.named_parameters():  # dedups shared parameters by identity
        data = p.data
        orig_device = data.device
        x = data.cpu()
        if kind == "meanvar":
            new = _meanvar(x, gen)
        elif kind == "shuffle" or x.ndim < 2:
            new = _shuffle(x, gen)
        else:
            new = _spectrum(x, gen)
            n_matrices += 1
        p.data.copy_(new.to(orig_device))
        n_tensors += 1
    return {"n_tensors": n_tensors, "n_matrices": n_matrices}
