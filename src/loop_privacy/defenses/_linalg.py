"""Small float64 linear-algebra helpers shared by the Phase 2 defenses (CPU, no D x D matrices)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


def f64(x) -> Tensor:
    """numpy / torch (any device, any dtype) -> contiguous float64 CPU tensor."""
    if isinstance(x, Tensor):
        return x.detach().to(device="cpu", dtype=torch.float64).contiguous()
    return torch.as_tensor(np.asarray(x), dtype=torch.float64).contiguous()


def span_basis(M: Tensor, max_rank: Optional[int] = None, rtol: float = 1e-9) -> Tensor:
    """Orthonormal basis [D, m] of the row space of M [n, D] (thin SVD; singular values > rtol * s_max)."""
    if M.shape[0] == 0:
        return M.new_zeros((M.shape[1], 0))
    _, s, Vh = torch.linalg.svd(M, full_matrices=False)
    if s.numel() == 0 or float(s[0]) <= 0.0:
        return M.new_zeros((M.shape[1], 0))
    m = int((s > rtol * s[0]).sum())
    if max_rank is not None:
        m = min(m, int(max_rank))
    return Vh[:m].T.contiguous()


def sym_pow(S: Tensor, p: float, floor: float = 1e-12) -> Tensor:
    """S^p for a symmetric PSD matrix (eigenvalues clamped at ``floor`` * max eigenvalue)."""
    evals, evecs = torch.linalg.eigh((S + S.T) / 2)
    evals = evals.clamp_min(floor * float(evals.max().clamp_min(1e-300)))
    return (evecs * evals.pow(p)) @ evecs.T


def orth_columns(M: Tensor, rtol: float = 1e-8) -> Tensor:
    """Orthonormal basis of the column space of M [m, k] (drops numerically dependent columns)."""
    if M.shape[1] == 0:
        return M
    U, s, _ = torch.linalg.svd(M, full_matrices=False)
    if s.numel() == 0 or float(s[0]) <= 0.0:
        return M[:, :0]
    return U[:, : int((s > rtol * s[0]).sum())]


def project_out(M: Tensor, V: Tensor) -> Tensor:
    """(I - V V^T) M for orthonormal V [m, r]."""
    return M if V.shape[1] == 0 else M - V @ (V.T @ M)
