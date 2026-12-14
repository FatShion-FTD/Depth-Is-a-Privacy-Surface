"""LoopNull: step-indexed, multi-rank, retain-preserving concept erasure for looped LMs (Ouro / Huginn / Parcae).

Eraser family (affine, low rank, idempotent -- the D x D projector is never formed):

    r(x) = x - ((x - mu) @ U) @ A.T,        U, A in R^{D x k},   U^T A = I_k

Retain-preserving LEACE (``metric="retain"``, default)
-----------------------------------------------------
Let C (D x c) hold the concept patterns (class-mean offsets = cross-covariance columns, optionally multi-view /
bootstrap offsets and second-order directions) and Sigma = Cov_retain. Every affine eraser whose output is linearly
guarded on the concept data (Cov(r(x), z) = 0  <=>  (I - A U^T) C = 0) and that minimises E_retain ||r(x) - x||_M^2
for *any* PSD M is (LEACE theorem, Belrose et al. 2023, applied to the retain distribution):

    V = orth(Sigma^{-1/2} C),   A = Sigma^{1/2} V,   U = Sigma^{-1/2} V,   mu = mu_retain
    <=>  P = I - Sigma U (U^T Sigma U)^{-1} U^T   with readouts U = Sigma^{-1} C        (the gamma = 0 member of
         I - Sigma U (U^T Sigma U + gamma I)^{-1} U^T).

Sigma is regularised by *shrinkage*, Sigma_a = (1 - a) S + a * sbar * I (sbar = mean non-null eigenvalue of S), not
by gamma > 0: gamma > 0 breaks U^T A = I, so P is no longer idempotent and C is no longer annihilated (guardedness
is lost), whereas any PD Sigma keeps both exactly. All algebra runs in Q = orthonormal basis of span{centred concept
rows, centred retain rows (or their top PCs)}; Sigma_a maps span(Q) onto itself, so the m = dim(Q) << D coordinate
computation is exact (for > ``max_retain_rank`` retain rows: exact for the PPCA model S ~ top-PCs + isotropic).

``metric="concept"`` = classic LEACE (Sigma = Cov_concept); ``metric="euclid"`` = orthogonal projection (INLP/RLACE
style; no retain preservation, *not* guarding against ridge-standardised probes -- cf. Phase 1 refit = 1.000).

Multi-rank (k in {1, 4, 8, 16, 32}) for a binary or few-class concept: greedy whitened basis over ordered blocks
  1. global first-order block   sqrt(p_c)(mu_c - mu)       (k = 1, binary => exactly classic rank-1 LEACE)
  2. per-view first-order blocks (hop / category / policy-vs-open ...)
  3. group-bootstrap offsets of block 1 (covers the A -> B sampling-uncertainty of the concept direction)
  4. second-order block: top eigenvectors of sum_c p_c (Sigma_c^w - mean_c Sigma_c^w)^2 in whitened coordinates
     (the regularised generalised eigenproblem (Sigma_1 - Sigma_0) v = lambda Sigma_a v for binary concepts): the
     quadratic information that the next loop's nonlinearity re-linearises ("regeneration").
``method="inlp"`` instead iterates shrinkage-LDA readouts on the progressively erased data.

Step indexing: ``LoopNullStack`` maps loop step r -> eraser (``hold``: unfitted steps reuse the nearest earlier fitted
eraser) plus an optional prelude eraser (Huginn / Parcae ``e``, re-injected at every step). ``fit_loopnull`` fits
either *static* (one base-model pass, every step fit on undefended states) or *sequential* (fit P_1, apply it,
re-collect step-2 states, fit P_2, ...), so every eraser is guarded on the distribution it actually sees.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from ._linalg import f64, orth_columns, project_out, span_basis

ArrayLike = Union[np.ndarray, Tensor]
METRICS = ("retain", "concept", "euclid")
METHODS = ("leace", "inlp")

__all__ = [
    "LowRankEraser", "EraserGeometry", "EraserFit", "LoopNullStack", "LoopNullFitResult", "StepBatch",
    "LinearRiskGate", "MLPProbeConfig", "build_geometry", "fit_eraser", "fit_loopnull", "calibrate_threshold",
    "linear_signal", "make_group_folds", "auc_score", "ridge_oof_scores", "mlp_oof_scores", "RidgeProbe",
    "evaluate_representation_erasure", "rel_perturbation", "next_token_kl", "compose_gated",
]  # fmt: skip


# ============================================================================================ eraser


class LowRankEraser:
    """r(x) = x - ((x - mu) @ U) @ A.T  (float64 master copy on CPU; device copies cached per (device, dtype))."""

    def __init__(self, U: ArrayLike, A: ArrayLike, mu: Optional[ArrayLike] = None, meta: Optional[dict] = None):
        U, A = f64(U), f64(A)
        if U.dim() != 2 or U.shape != A.shape:
            raise ValueError(f"U {tuple(U.shape)} and A {tuple(A.shape)} must both be [D, k]")
        self.U, self.A = U, A
        self.mu = None if mu is None else f64(mu).reshape(-1)
        if self.mu is not None and self.mu.numel() != U.shape[0]:
            raise ValueError(f"mu has {self.mu.numel()} entries, expected {U.shape[0]}")
        self.meta: dict = dict(meta or {})
        self._cache: Dict[Tuple[str, torch.dtype], Tuple[Tensor, Tensor, Optional[Tensor]]] = {}

    @classmethod
    def identity(cls, dim: int) -> "LowRankEraser":
        z = torch.zeros(dim, 0, dtype=torch.float64)
        return cls(z, z.clone(), None, {"kind": "identity"})

    @property
    def dim(self) -> int:
        return int(self.U.shape[0])

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    def _tensors(self, device, dtype) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        key = (str(device), dtype)
        if key not in self._cache:
            mu = None if self.mu is None else self.mu.to(device=device, dtype=dtype)
            self._cache[key] = (self.U.to(device=device, dtype=dtype), self.A.to(device=device, dtype=dtype), mu)
        return self._cache[key]

    def clear_cache(self) -> None:
        self._cache.clear()

    def apply(self, x: ArrayLike, dtype: Optional[torch.dtype] = None):
        """Erase the last dim of ``x`` (numpy in -> numpy out; tensors keep device and dtype)."""
        if not isinstance(x, Tensor):
            return self.apply(torch.as_tensor(np.asarray(x, dtype=np.float64))).numpy()
        if self.rank == 0:
            return x
        cdt = dtype or (torch.float64 if x.device.type == "cpu" else torch.float32)
        U, A, mu = self._tensors(x.device, cdt)
        xc = x.to(cdt)
        coef = ((xc - mu) if mu is not None else xc) @ U
        return (xc - coef @ A.T).to(x.dtype)

    __call__ = apply

    def readout(self, x: ArrayLike) -> Tensor:
        """U^T (x - mu): the k coordinates the eraser zeroes (constant after erasure)."""
        x = f64(x)
        return ((x - self.mu) if self.mu is not None else x) @ self.U

    def fn(self, device, dtype: torch.dtype = torch.float32) -> Callable[[Tensor], Tensor]:
        """Closure for ``InterventionSpec(fn=...)`` (receives float32 vectors on ``device``)."""
        if self.rank == 0:
            return lambda x: x
        U, A, mu = self._tensors(torch.device(device), dtype)

        def _erase(x: Tensor) -> Tensor:
            coef = ((x - mu) if mu is not None else x) @ U
            return x - coef @ A.T

        return _erase

    def dense(self) -> Tensor:
        """I - A U^T (testing / tiny D only)."""
        return torch.eye(self.dim, dtype=torch.float64) - self.A @ self.U.T

    def __repr__(self) -> str:
        return f"LowRankEraser(D={self.dim}, k={self.rank}, kind={self.meta.get('kind', '?')})"


# ============================================================================================ geometry


@dataclass
class EraserGeometry:
    """Metric restricted to span(Q): Sigma_a|_Q = M (m x m); ``M_half`` / ``M_ihalf`` = M^{+-1/2} (None = identity)."""

    Q: Tensor
    mu: Tensor
    M_half: Optional[Tensor]
    M_ihalf: Optional[Tensor]
    metric: str
    shrinkage: float
    info: dict = field(default_factory=dict)

    @property
    def m(self) -> int:
        return int(self.Q.shape[1])

    def coords(self, X: ArrayLike) -> Tensor:
        return (f64(X) - self.mu) @ self.Q

    def whiten(self, Xq: Tensor) -> Tensor:
        return Xq if self.M_ihalf is None else Xq @ self.M_ihalf

    def whiten_patterns(self, Cq: Tensor) -> Tensor:
        """Concept patterns (Q coords, columns) -> whitened directions M^{-1/2} C."""
        return Cq if self.M_ihalf is None else self.M_ihalf @ Cq

    def whiten_readouts(self, Wq: Tensor) -> Tensor:
        """Readout directions (Q coords, columns) -> whitened directions M^{1/2} W (so that U = M^{-1/2} V ~ W)."""
        return Wq if self.M_half is None else self.M_half @ Wq

    def erase_coords(self, Xq: Tensor, V: Tensor) -> Tensor:
        """Apply the eraser of whitened basis V to Q-coordinates (centred at ``mu``)."""
        if V.shape[1] == 0:
            return Xq
        Uq = V if self.M_ihalf is None else self.M_ihalf @ V
        Aq = V if self.M_half is None else self.M_half @ V
        return Xq - (Xq @ Uq) @ Aq.T

    def make_eraser(self, V: Tensor, meta: Optional[dict] = None) -> LowRankEraser:
        Uq = V if self.M_ihalf is None else self.M_ihalf @ V
        Aq = V if self.M_half is None else self.M_half @ V
        return LowRankEraser(self.Q @ Uq, self.Q @ Aq, self.mu, meta)


def _sym_sqrt_pair(M: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    evals, evecs = torch.linalg.eigh((M + M.T) / 2)
    evals = evals.clamp_min(1e-300)
    s = evals.sqrt()
    return (evecs * s) @ evecs.T, (evecs / s) @ evecs.T, evals


def build_geometry(
    X_concept: ArrayLike,
    X_retain: Optional[ArrayLike] = None,
    metric: str = "retain",
    shrinkage: float = 0.1,
    max_retain_rank: int = 1024,
    rtol: float = 1e-9,
    seed: int = 0,
) -> EraserGeometry:
    """Span basis Q and shrinkage metric M = Q^T Sigma_a Q.

    ``metric``: "retain" (Sigma = Cov(X_retain), mu = mean(X_retain); falls back to X_concept if no retain set),
    "concept" (classic LEACE) or "euclid" (Sigma = I, orthogonal projection). ``shrinkage`` a in (0, 1].
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    Xc = f64(X_concept)
    Xr = None if X_retain is None else f64(X_retain)
    if Xr is not None and Xr.shape[1] != Xc.shape[1]:
        raise ValueError(f"retain dim {Xr.shape[1]} != concept dim {Xc.shape[1]}")
    base = Xc if (metric == "concept" or Xr is None) else Xr
    mu = base.mean(0)
    rows = [Xc - Xc.mean(0)]
    info: Dict[str, Any] = {"n_concept": int(Xc.shape[0]), "n_retain": 0 if Xr is None else int(Xr.shape[0])}
    retain_pcs = None
    if Xr is not None:
        Xr_c = Xr - Xr.mean(0)
        if Xr.shape[0] > max_retain_rank:  # PPCA compression of a large (all-token) retain set
            q = min(max_retain_rank + 16, min(Xr_c.shape))
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                _, _, Vr = torch.svd_lowrank(Xr_c, q=q, niter=4)
            retain_pcs = Vr[:, :max_retain_rank]
            rows.append(retain_pcs.T)
            info["retain_compressed_to"] = int(retain_pcs.shape[1])
        else:
            rows.append(Xr_c)
    Q = span_basis(torch.cat(rows, 0), rtol=rtol)
    info["m"] = int(Q.shape[1])
    if metric == "euclid":
        return EraserGeometry(Q, mu, None, None, metric, 0.0, info)
    a = float(shrinkage)
    if not 0.0 < a <= 1.0:
        raise ValueError("shrinkage must be in (0, 1] (the restricted metric is singular at 0)")
    Z = (base - mu) @ Q
    n = Z.shape[0]
    S = Z.T @ Z / max(n - 1, 1)
    r_eff = max(1, min(n - 1, base.shape[1]))
    tot = float((base - mu).pow(2).sum()) / max(n - 1, 1)  # full trace (incl. variance outside span(Q))
    sbar = tot / r_eff if tot > 0 else 1.0
    M = (1.0 - a) * S + a * sbar * torch.eye(Q.shape[1], dtype=torch.float64)
    M_half, M_ihalf, evals = _sym_sqrt_pair(M)
    info.update(sbar=sbar, cond=float(evals.max() / evals.min()))
    return EraserGeometry(Q, mu, M_half, M_ihalf, metric, a, info)


# ============================================================================================ concept blocks


def _classes(y: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(y))


def _first_order_block(Xq: Tensor, y: np.ndarray, classes: np.ndarray, weight: float = 1.0) -> Tensor:
    """Columns sqrt(p_c) (mu_c - mu) (between-class scatter factor; binary -> rank 1)."""
    n = Xq.shape[0]
    mu = Xq.mean(0)
    cols = []
    for c in classes:
        sel = torch.as_tensor(y == c)
        nc = int(sel.sum())
        cols.append(torch.zeros_like(mu) if nc == 0 else math.sqrt(nc / n) * (Xq[sel].mean(0) - mu))
    return weight * torch.stack(cols, 1)


def _view_blocks(Xq: Tensor, y: np.ndarray, classes: np.ndarray, views: Sequence[np.ndarray]) -> Optional[Tensor]:
    blocks, n = [], Xq.shape[0]
    for v in views:
        v = np.asarray(v)
        if v.shape[0] != n:
            raise ValueError(f"view array has {v.shape[0]} rows, expected {n}")
        for val in np.unique(v):
            sel = v == val
            ys = y[sel]
            if len(np.unique(ys)) < 2 or sel.sum() < 4:
                continue
            blocks.append(_first_order_block(Xq[torch.as_tensor(sel)], ys, classes, math.sqrt(sel.sum() / n)))
    return torch.cat(blocks, 1) if blocks else None


def _bootstrap_block(
    Xq: Tensor, y: np.ndarray, classes: np.ndarray, groups: Optional[np.ndarray], n_boot: int, seed: int
) -> Optional[Tensor]:
    if n_boot <= 0:
        return None
    rng = np.random.default_rng(seed)
    g = np.arange(len(y)) if groups is None else np.asarray(groups)
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    ref = _first_order_block(Xq, y, classes)
    cols = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[idx])) < 2:
            continue
        cols.append(_first_order_block(Xq[torch.as_tensor(idx)], y[idx], classes) - ref)
    return torch.cat(cols, 1) if cols else None


def _second_order_block(Xw: Tensor, y: np.ndarray, classes: np.ndarray, max_dirs: int) -> Optional[Tensor]:
    """Top eigvecs of G = sum_c p_c D_c^2, D_c = Sigma_c - sum_c' p_c' Sigma_c' (whitened coords; in the span of the
    class-centred rows, dimension <= n). Columns scaled by sqrt(eigval) so block-SVD keeps the eigen order."""
    if max_dirs <= 0:
        return None
    n = Xw.shape[0]
    Zs, ps = [], []
    for c in classes:
        sel = torch.as_tensor(y == c)
        if int(sel.sum()) < 2:
            continue
        Zs.append(Xw[sel] - Xw[sel].mean(0))
        ps.append(int(sel.sum()) / n)
    if len(Zs) < 2:
        return None
    P = span_basis(torch.cat(Zs, 0))  # [m, p]
    if P.shape[1] == 0:
        return None
    covs = [(Z @ P).T @ (Z @ P) / Z.shape[0] for Z in Zs]
    mean_cov = sum(p * C for p, C in zip(ps, covs))
    G = sum(p * (C - mean_cov) @ (C - mean_cov) for p, C in zip(ps, covs))
    evals, evecs = torch.linalg.eigh((G + G.T) / 2)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    keep = evals > 1e-10 * float(evals[0].clamp_min(1e-300))
    k = min(int(keep.sum()), max_dirs)
    if k == 0:
        return None
    return (P @ evecs[:, :k]) * evals[:k].sqrt()


def _greedy_basis(blocks: Sequence[Tuple[str, Tensor]], k: int, rtol: float = 1e-6) -> Tuple[Tensor, List[str]]:
    """Orthonormal whitened basis: fill up to k columns block by block (each block projected off the current basis,
    its left singular vectors taken in singular-value order)."""
    m = blocks[0][1].shape[0]
    V = torch.zeros(m, 0, dtype=torch.float64)
    src: List[str] = []
    for name, B in blocks:
        if V.shape[1] >= k:
            break
        if B is None or B.numel() == 0:
            continue
        ref = float(torch.linalg.matrix_norm(B, ord=2))
        if ref <= 0:
            continue
        R = project_out(project_out(B, V), V)
        U, s, _ = torch.linalg.svd(R, full_matrices=False)
        good = int((s > rtol * ref).sum())
        take = min(good, k - V.shape[1])
        if take <= 0:
            continue
        V = torch.cat([V, U[:, :take]], 1)
        V, _ = torch.linalg.qr(V)  # re-orthonormalise (numerical hygiene)
        src += [name] * take
    return V, src


def _lda_readout(Xe: Tensor, y: np.ndarray, classes: np.ndarray, shrinkage: float) -> Tensor:
    """Shrinkage-LDA readout (top discriminant) in the given coordinates."""
    n, m = Xe.shape
    Zs = [Xe[torch.as_tensor(y == c)] for c in classes]
    Zs = [Z for Z in Zs if Z.shape[0] > 0]
    Sw = sum((Z - Z.mean(0)).T @ (Z - Z.mean(0)) for Z in Zs) / max(n - len(Zs), 1)
    lam = shrinkage * float(torch.trace(Sw)) / max(1, min(n - len(Zs), m)) + 1e-12
    W = Sw + lam * torch.eye(m, dtype=torch.float64)
    B = _first_order_block(Xe, y, classes)
    evals, evecs = torch.linalg.eigh((W + W.T) / 2)
    Wih = (evecs / evals.clamp_min(1e-300).sqrt()) @ evecs.T
    U, s, _ = torch.linalg.svd(Wih @ B, full_matrices=False)
    return Wih @ U[:, 0] if s.numel() and float(s[0]) > 0 else torch.zeros(m, dtype=torch.float64)


def _inlp_basis(Xq: Tensor, y: np.ndarray, classes: np.ndarray, geo: EraserGeometry, k: int, shrinkage: float):
    V = torch.zeros(geo.m, 0, dtype=torch.float64)
    hist: List[float] = []
    for _ in range(k):
        Xe = geo.erase_coords(Xq, V)
        w = _lda_readout(Xe, y, classes, shrinkage)
        if float(w.norm()) == 0.0:
            break
        v = geo.whiten_readouts(w[:, None])
        ref = float(v.norm())
        v = project_out(project_out(v, V), V)
        if float(v.norm()) < 1e-8 * ref:
            break
        hist.append(auc_score((Xe @ w).numpy(), y) if len(classes) == 2 else float("nan"))  # in-sample probe AUC
        V = torch.cat([V, v / v.norm()], 1)
    return V, ["inlp"] * V.shape[1], hist


# ============================================================================================ fitting


@dataclass
class EraserFit:
    eraser: LowRankEraser
    geometry: EraserGeometry
    V: Tensor
    info: dict

    def random_controls(self, n: int, seed: int = 0, rank: Optional[int] = None) -> List[LowRankEraser]:
        """Random-Orth-k: equal-rank erasers drawn in whitened coordinates inside span(Q), whitened-orthogonal to V
        (U_rand^T Sigma_a U = 0 and U^T A_rand = 0: the concept readout U^T x is left *exactly* unchanged)."""
        geo, V = self.geometry, self.V
        k = int(rank or V.shape[1])
        k = min(k, geo.m - V.shape[1])
        if k < int(rank or V.shape[1]):
            warnings.warn(f"span(Q) too small for equal-rank random controls; using rank {k}")
        gen = torch.Generator().manual_seed(int(seed))
        out = []
        for j in range(n):
            G = torch.randn(geo.m, k, generator=gen, dtype=torch.float64)
            G = project_out(project_out(G, V), V)
            Vr = orth_columns(G)[:, :k]
            Vr = project_out(Vr, V)
            Vr, _ = torch.linalg.qr(Vr)
            out.append(geo.make_eraser(Vr, {"kind": "random_orth", "seed": int(seed), "j": j, "rank": k}))
        return out


def linear_signal(X: ArrayLike, y: np.ndarray) -> float:
    """||Cov(x, onehot(y))||_F: zero <=> linearly guarded (no linear probe beats a constant)."""
    X = f64(X)
    y = np.asarray(y)
    classes = _classes(y)
    Y = torch.as_tensor((y[:, None] == classes[None, :]).astype(np.float64))
    return float(torch.linalg.matrix_norm((X - X.mean(0)).T @ (Y - Y.mean(0))) / X.shape[0])


def fit_eraser(
    X_concept: ArrayLike,
    y: np.ndarray,
    *,
    rank: int,
    X_retain: Optional[ArrayLike] = None,
    metric: str = "retain",
    method: str = "leace",
    shrinkage: float = 0.1,
    views: Optional[Sequence[np.ndarray]] = None,
    groups: Optional[np.ndarray] = None,
    n_boot: int = 0,
    second_order: bool = True,
    max_second_order: int = 64,
    max_retain_rank: int = 1024,
    seed: int = 0,
    geometry: Optional[EraserGeometry] = None,
) -> EraserFit:
    """Fit one rank-<=k eraser for concept labels ``y`` (binary or multi-class) on rows of ``X_concept``."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    Xc = f64(X_concept)
    y = np.asarray(y)
    if Xc.shape[0] != y.shape[0]:
        raise ValueError(f"{Xc.shape[0]} rows vs {y.shape[0]} labels")
    classes = _classes(y)
    if len(classes) < 2:
        raise ValueError("concept labels need at least two classes")
    geo = geometry or build_geometry(Xc, X_retain, metric, shrinkage, max_retain_rank, seed=seed)
    Xq = geo.coords(Xc)
    hist: List[float] = []
    if method == "leace":
        blocks: List[Tuple[str, Optional[Tensor]]] = [("global", geo.whiten_patterns(_first_order_block(Xq, y, classes)))]
        if views:
            vb = _view_blocks(Xq, y, classes, views)
            blocks.append(("views", None if vb is None else geo.whiten_patterns(vb)))
        bb = _bootstrap_block(Xq, y, classes, groups, n_boot, seed)
        blocks.append(("bootstrap", None if bb is None else geo.whiten_patterns(bb)))
        if second_order:
            blocks.append(("second_order", _second_order_block(geo.whiten(Xq), y, classes, max_second_order)))
        V, src = _greedy_basis([(n, b) for n, b in blocks if b is not None], int(rank))
    else:
        V, src, hist = _inlp_basis(Xq, y, classes, geo, int(rank), shrinkage)
    info = {
        "rank": int(V.shape[1]), "requested_rank": int(rank), "metric": geo.metric, "method": method,
        "sources": {s: src.count(s) for s in dict.fromkeys(src)}, "m": geo.m, "inlp_auc": hist,
        **{k: v for k, v in geo.info.items() if k in ("sbar", "cond", "retain_compressed_to")},
    }  # fmt: skip
    eraser = geo.make_eraser(V, {"kind": f"{method}_{geo.metric}", **info})
    return EraserFit(eraser, geo, V, info)


# ============================================================================================ step stacks


@dataclass
class LoopNullStack:
    """Loop step r (1-indexed) -> eraser, plus an optional prelude (``e``) eraser applied at every re-injection."""

    steps: Dict[int, LowRankEraser] = field(default_factory=dict)
    prelude: Optional[LowRankEraser] = None
    hold: bool = True  # unfitted steps reuse the nearest earlier fitted eraser
    max_step: Optional[int] = None  # step erasers beyond this are inactive (sequential-fit views)
    name: str = ""

    def eraser_at(self, r: int) -> Optional[LowRankEraser]:
        if self.max_step is not None and r > self.max_step:
            return None
        if r in self.steps:
            return self.steps[r]
        if not self.hold:
            return None
        prev = [s for s in self.steps if s < r]
        return self.steps[max(prev)] if prev else None

    def view(self, max_step: Optional[int]) -> "LoopNullStack":
        return dataclasses.replace(self, steps=dict(self.steps), max_step=max_step)

    def active_steps(self, num_steps: int) -> List[int]:
        return [r for r in range(1, num_steps + 1) if (e := self.eraser_at(r)) is not None and e.rank > 0]

    def is_empty(self, num_steps: int) -> bool:
        return not self.active_steps(num_steps) and (self.prelude is None or self.prelude.rank == 0)

    def interventions(self, num_steps: int, device, positions: Any = "last", site: str = "resid") -> list:
        """One ``InterventionSpec`` per distinct eraser (steps grouped) + the prelude eraser (site="prelude")."""
        from ..models.base import InterventionSpec  # lazy: keeps this module importable without model deps

        by_id: Dict[int, Tuple[LowRankEraser, List[int]]] = {}
        for r in self.active_steps(num_steps):
            e = self.eraser_at(r)
            by_id.setdefault(id(e), (e, []))[1].append(r)
        specs = []
        if self.prelude is not None and self.prelude.rank > 0:
            specs.append(InterventionSpec("prelude", steps=None, fn=self.prelude.fn(device), positions=positions))
        for e, rs in by_id.values():
            specs.append(InterventionSpec(site, steps=tuple(rs), fn=e.fn(device), positions=positions))
        return specs

    def summary(self) -> dict:
        return {
            "name": self.name, "hold": self.hold,
            "steps": {int(r): e.rank for r, e in sorted(self.steps.items())},
            "prelude_rank": None if self.prelude is None else self.prelude.rank,
        }  # fmt: skip


@dataclass
class StepBatch:
    """States returned by a collect callback: concept rows (aligned with ``y``) and optional retain rows per step."""

    concept: Dict[int, Tensor]
    retain: Dict[int, Tensor] = field(default_factory=dict)
    prelude_concept: Optional[Tensor] = None
    prelude_retain: Optional[Tensor] = None


CollectFn = Callable[[LoopNullStack, int, bool], StepBatch]  # (active stack, steps to run, want prelude) -> states


@dataclass
class LoopNullFitResult:
    stack: LoopNullStack
    random_stacks: List[LoopNullStack]
    diagnostics: dict


def fit_loopnull(
    collect: CollectFn,
    fit_steps: Sequence[int],
    y: np.ndarray,
    *,
    rank: int,
    mode: str = "sequential",
    prelude: bool = False,
    prelude_rank: Optional[int] = None,
    hold: bool = True,
    n_random: int = 0,
    seed: int = 0,
    name: Optional[str] = None,
    log: Optional[Callable[[str], None]] = None,
    **fit_kw,
) -> LoopNullFitResult:
    """Static or sequential step-indexed fitting.

    sequential: [prelude eraser on base e] -> for r in fit_steps: collect states with the stack *restricted to steps
    < r* (held erasers cover unfitted intermediate steps, step r itself is unedited) -> fit P_r -> add it. Each P_r is
    therefore exactly guarded on the step-r distribution it will see at inference (given the upstream erasers).
    static: one undefended pass, every P_r (and the prelude eraser) fit on base states.
    ``fit_kw`` go to ``fit_eraser`` (metric, method, shrinkage, views, groups, n_boot, second_order, ...).
    """
    if mode not in ("sequential", "static"):
        raise ValueError("mode must be 'sequential' or 'static'")
    fit_steps = sorted({int(r) for r in fit_steps})
    if not fit_steps or fit_steps[0] < 1:
        raise ValueError("fit_steps must be non-empty, 1-indexed")
    y = np.asarray(y)
    say = log or (lambda s: None)
    stack = LoopNullStack(hold=hold, name=name or f"{mode}_k{rank}")
    rand = [LoopNullStack(hold=hold, name=f"random_orth_k{rank}_{j}") for j in range(n_random)]
    diag: Dict[str, Any] = {"mode": mode, "rank": rank, "fit_steps": fit_steps, "steps": {}}

    def fit_one(Xc: Tensor, Xr: Optional[Tensor], k: int, tag: str, salt: int) -> EraserFit:
        fr = fit_eraser(Xc, y, rank=k, X_retain=Xr, seed=seed + salt, **fit_kw)
        post = linear_signal(fr.eraser(f64(Xc)), y)
        pre = linear_signal(Xc, y)
        diag["steps"][tag] = {**fr.info, "signal_pre": pre, "signal_post": post}
        say(f"[{stack.name}] {tag}: rank {fr.info['rank']} {fr.info['sources']} signal {pre:.4g} -> {post:.2e}")
        return fr

    def add_random(fr: EraserFit, setter: Callable[[LoopNullStack, LowRankEraser], None], salt: int) -> None:
        for st, e in zip(rand, fr.random_controls(n_random, seed=seed + 7919 + salt)):
            setter(st, e)

    def set_prelude(st: LoopNullStack, e: LowRankEraser) -> None:
        st.prelude = e

    def set_step(r: int) -> Callable[[LoopNullStack, LowRankEraser], None]:
        def _set(st: LoopNullStack, e: LowRankEraser) -> None:
            st.steps[r] = e

        return _set

    if mode == "static":
        b = collect(stack.view(0), fit_steps[-1], prelude)
        if prelude:
            fr = fit_one(b.prelude_concept, b.prelude_retain, prelude_rank or rank, "prelude", 0)
            stack.prelude = fr.eraser
            add_random(fr, set_prelude, 0)
        for r in fit_steps:
            fr = fit_one(b.concept[r], b.retain.get(r), rank, f"r{r}", r)
            stack.steps[r] = fr.eraser
            add_random(fr, set_step(r), r)
    else:
        if prelude:
            b = collect(stack.view(0), fit_steps[0], True)
            fr = fit_one(b.prelude_concept, b.prelude_retain, prelude_rank or rank, "prelude", 0)
            stack.prelude = fr.eraser
            add_random(fr, set_prelude, 0)
        for r in fit_steps:
            b = collect(stack.view(r - 1), r, False)
            fr = fit_one(b.concept[r], b.retain.get(r), rank, f"r{r}", r)
            stack.steps[r] = fr.eraser
            add_random(fr, set_step(r), r)
    return LoopNullFitResult(stack, rand, diag)


# ============================================================================================ gate


def calibrate_threshold(benign_scores: ArrayLike, target_fpr: float) -> float:
    """tau with flag = score > tau and empirical benign FPR <= target_fpr (tau = (floor(fpr*n)+1)-th largest)."""
    s = np.sort(np.asarray(benign_scores, dtype=np.float64))[::-1]
    if s.size == 0:
        raise ValueError("no benign calibration scores")
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1)")
    n_fp = int(math.floor(target_fpr * s.size + 1e-9))
    return float(s[n_fp]) if n_fp < s.size else -math.inf


class LinearRiskGate:
    """Whitened (shrinkage-LDA) linear risk probe on a shallow loop-step state; flag = score > tau."""

    def __init__(self, shrinkage: float = 0.1, target_fpr: float = 0.05, step: Optional[int] = None):
        self.shrinkage, self.target_fpr, self.step = float(shrinkage), float(target_fpr), step
        self.w: Optional[Tensor] = None
        self.b: Optional[Tensor] = None
        self.tau: Optional[float] = None
        self.info: dict = {}

    def fit(self, X: ArrayLike, y: np.ndarray) -> "LinearRiskGate":
        X, y = f64(X), np.asarray(y).astype(int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("gate labels must be binary {0, 1} (1 = risky)")
        mu = X.mean(0)
        Q = span_basis(X - mu)
        Z = (X - mu) @ Q
        z1, z0 = Z[torch.as_tensor(y == 1)], Z[torch.as_tensor(y == 0)]
        R = torch.cat([z1 - z1.mean(0), z0 - z0.mean(0)], 0)
        n, m = R.shape[0], Z.shape[1]
        Sw = R.T @ R / max(n - 2, 1)
        sbar = float(torch.trace(Sw)) / max(1, min(n - 2, X.shape[1])) + 1e-12
        M = (1 - self.shrinkage) * Sw + self.shrinkage * sbar * torch.eye(m, dtype=torch.float64)
        wq = torch.linalg.solve(M, z1.mean(0) - z0.mean(0))
        self.w = Q @ wq
        self.b = mu + Q @ ((z1.mean(0) + z0.mean(0)) / 2)
        return self

    def score(self, X: ArrayLike) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("gate not fitted")
        return ((f64(X) - self.b) @ self.w).numpy()

    def calibrate(self, X_benign: ArrayLike, target_fpr: Optional[float] = None) -> float:
        fpr = self.target_fpr if target_fpr is None else float(target_fpr)
        self.target_fpr, self.tau = fpr, calibrate_threshold(self.score(X_benign), fpr)
        return self.tau

    def fit_calibrate_oof(
        self, X: ArrayLike, y: np.ndarray, groups: np.ndarray, n_folds: int = 5, seed: int = 0,
        target_fpr: Optional[float] = None,
    ) -> "LinearRiskGate":  # fmt: skip
        """Fit on all rows; tau from group-disjoint out-of-fold scores of the benign rows (no calibration reuse)."""
        X, y = f64(X), np.asarray(y).astype(int)
        oof = np.full(len(y), np.nan)
        for tr, te in make_group_folds(y, groups, n_folds, seed):
            if len(np.unique(y[tr])) < 2:
                continue
            g = LinearRiskGate(self.shrinkage).fit(X[torch.as_tensor(tr)], y[tr])
            oof[te] = g.score(X[torch.as_tensor(te)])
        ok = ~np.isnan(oof)
        self.fit(X, y)
        self._oof, self._oof_y = oof[ok], y[ok]
        return self.recalibrate(self.target_fpr if target_fpr is None else float(target_fpr))

    def recalibrate(self, target_fpr: float) -> "LinearRiskGate":
        """Set tau from the stored out-of-fold benign scores (after ``fit_calibrate_oof``) at a new target FPR."""
        oof, y = self._oof, self._oof_y
        self.target_fpr = float(target_fpr)
        self.tau = calibrate_threshold(oof[y == 0], self.target_fpr)
        self.info = {"oof_auc": auc_score(oof, y), "oof_tpr": float(np.mean(oof[y == 1] > self.tau)),
                     "oof_fpr": float(np.mean(oof[y == 0] > self.tau))}  # fmt: skip
        return self

    def copy(self) -> "LinearRiskGate":
        import copy

        return copy.copy(self)

    def flag(self, X: ArrayLike) -> np.ndarray:
        if self.tau is None:
            raise RuntimeError("gate not calibrated")
        return self.score(X) > self.tau

    def route(self, X: ArrayLike, gated: bool = True) -> np.ndarray:
        """Rows that receive the defense: gate flags, or every row when ``gated=False`` (forced ablation)."""
        n = f64(X).shape[0]
        return self.flag(X) if gated else np.ones(n, dtype=bool)

    def evaluate(self, X: ArrayLike, y: np.ndarray) -> dict:
        s, y = self.score(X), np.asarray(y).astype(int)
        f = s > self.tau
        return {
            "auc": auc_score(s, y) if len(np.unique(y)) == 2 else float("nan"),
            "tpr": float(f[y == 1].mean()) if (y == 1).any() else float("nan"),
            "fpr": float(f[y == 0].mean()) if (y == 0).any() else float("nan"),
            "flag_rate": float(f.mean()), "tau": self.tau, "target_fpr": self.target_fpr,
        }  # fmt: skip


# ============================================================================================ audit


def make_group_folds(y: np.ndarray, groups: np.ndarray, n_folds: int = 5, seed: int = 0):
    """Group-disjoint (stratified when possible) folds as a list of (train_idx, test_idx)."""
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    y, groups = np.asarray(y), np.asarray(groups)
    k = min(int(n_folds), len(np.unique(groups)))
    if k < 2:
        raise ValueError("need >= 2 groups for group-disjoint folds")
    X0 = np.zeros((len(y), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X0, y, groups))
        except ValueError:
            folds = list(GroupKFold(k).split(X0, y, groups))
    return folds


def auc_score(scores: ArrayLike, y: np.ndarray, score_classes: Optional[Sequence] = None) -> float:
    """Binary AUC (positive = larger label) or macro one-vs-rest AUC for [N, K] scores in sorted-class order."""
    from sklearn.metrics import roc_auc_score

    s, y = np.asarray(scores, dtype=np.float64), np.asarray(y)
    classes = np.unique(y)
    if len(classes) < 2:
        return float("nan")
    if s.ndim == 1 or s.shape[1] == 1:
        if len(classes) != 2:
            raise ValueError("1-D scores need binary labels")
        v = s.reshape(-1)
        ok = np.isfinite(v)
        if int(ok.sum()) < 2 or len(np.unique(y[ok])) < 2:
            return float("nan")
        return float(roc_auc_score(y[ok] == classes[1], v[ok]))
    cols = list(classes) if score_classes is None else list(score_classes)
    if s.shape[1] != len(cols):
        raise ValueError(f"{s.shape[1]} score columns vs {len(cols)} classes")
    vals = []
    for i, c in enumerate(cols):
        v = s[:, i]
        ok = np.isfinite(v)
        n_ok = int(ok.sum())
        n_pos = int(np.sum(y[ok] == c))
        if 0 < n_pos < n_ok:
            vals.append(roc_auc_score(y[ok] == c, v[ok]))
    return float(np.mean(vals)) if vals else float("nan")


def _targets(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    if len(classes) == 2:
        return (y == classes[1]).astype(np.float64)[:, None]
    return (y[:, None] == classes[None, :]).astype(np.float64)


class _Standardizer:
    def fit(self, X: np.ndarray) -> "_Standardizer":
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.where(sd > 1e-8 * max(float(sd.max()), 1e-300), sd, 1.0)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd


def _ridge_dual(Z: np.ndarray, T: np.ndarray, lams_rel: Sequence[float]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Dual ridge (n << D) for several lambdas (relative to tr(K)/n): returns [(W [D, c], b [c]), ...]."""
    K = Z @ Z.T
    n = K.shape[0]
    scale = max(float(np.trace(K)) / n, 1e-12)
    b = T.mean(0)
    evals, evecs = np.linalg.eigh(K)
    proj = evecs.T @ (T - b)
    out = []
    for lam in lams_rel:
        alpha = evecs @ (proj / (evals + lam * scale)[:, None])
        out.append((Z.T @ alpha, b))
    return out


class RidgeProbe:
    """Standardise -> dual ridge; lambda by inner group-CV (or the single given value)."""

    def __init__(self, lams: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0), inner_folds: int = 3, seed: int = 0):
        self.lams, self.inner_folds, self.seed = tuple(lams), inner_folds, seed

    def _select(self, X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray]) -> float:
        if len(self.lams) == 1 or groups is None or len(np.unique(groups)) < 2 * self.inner_folds:
            return self.lams[len(self.lams) // 2]
        classes = np.unique(y)
        T = _targets(y, classes)
        S = np.full((len(self.lams), len(y), T.shape[1]), np.nan)
        for tr, te in make_group_folds(y, groups, self.inner_folds, self.seed):
            if len(np.unique(y[tr])) < len(classes):
                continue
            st = _Standardizer().fit(X[tr])
            for i, (W, b) in enumerate(_ridge_dual(st(X[tr]), T[tr], self.lams)):
                S[i, te] = st(X[te]) @ W + b
        ok = ~np.isnan(S[0, :, 0])
        if ok.sum() < 4 or len(np.unique(y[ok])) < 2:
            return self.lams[len(self.lams) // 2]
        aucs = [
            auc_score(S[i, ok][:, 0] if T.shape[1] == 1 else S[i, ok], y[ok], score_classes=classes)
            for i in range(len(self.lams))
        ]
        best = max(aucs)
        return max(l for l, a in zip(self.lams, aucs) if a >= best - 1e-9)  # ties -> stronger regularisation

    def fit(self, X: ArrayLike, y: np.ndarray, groups: Optional[np.ndarray] = None) -> "RidgeProbe":
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
        self.classes = np.unique(y)
        self.lam = self._select(X, y, groups)
        self.st = _Standardizer().fit(X)
        (self.W, self.b), = _ridge_dual(self.st(X), _targets(y, self.classes), [self.lam])
        return self

    def score(self, X: ArrayLike) -> np.ndarray:
        S = self.st(np.asarray(X, dtype=np.float64)) @ self.W + self.b
        return S[:, 0] if S.shape[1] == 1 else S


def _fill_scores(n: int, classes: np.ndarray) -> np.ndarray:
    return np.full(n, np.nan) if len(classes) == 2 else np.full((n, len(classes)), np.nan)


def ridge_oof_scores(
    X: ArrayLike, y: np.ndarray, folds, lams: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    groups: Optional[np.ndarray] = None, seed: int = 0,
) -> np.ndarray:  # fmt: skip
    """Fresh-refit linear ridge, out-of-fold scores (standardisation + lambda selection inside each train fold)."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    classes = np.unique(y)
    S = _fill_scores(len(y), classes)
    for tr, te in folds:
        if len(np.unique(y[tr])) < len(classes):
            continue
        p = RidgeProbe(lams, seed=seed).fit(X[tr], y[tr], None if groups is None else np.asarray(groups)[tr])
        S[te] = p.score(X[te])
    return S


@dataclass
class MLPProbeConfig:
    hidden: int = 128
    dropout: float = 0.2
    weight_decay: float = 1e-2
    lr: float = 1e-3
    epochs: int = 300
    pca_dim: int = 128
    n_seeds: int = 3
    device: str = "cpu"


def _fold_transform(X: np.ndarray, tr: np.ndarray, te: np.ndarray, pca_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Standardise + PCA fit on the *train* rows only (one global scale keeps the PCA spectrum)."""
    st = _Standardizer().fit(X[tr])
    Ztr, Zte = st(X[tr]), st(X[te])
    _, s, Vt = np.linalg.svd(Ztr, full_matrices=False)
    p = max(1, min(pca_dim, Ztr.shape[0] - 1, Vt.shape[0]))
    Ptr, Pte = Ztr @ Vt[:p].T, Zte @ Vt[:p].T
    scale = max(float(np.sqrt((s[:p] ** 2).sum() / max(Ztr.shape[0] - 1, 1) / p)), 1e-12)
    return Ptr / scale, Pte / scale


def _train_mlp(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, n_classes: int, cfg: MLPProbeConfig, seed: int):
    import torch.nn as nn

    dev = torch.device(cfg.device)
    out_dim = 1 if n_classes == 2 else n_classes
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(Xtr.shape[1], cfg.hidden), nn.LayerNorm(cfg.hidden), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, out_dim),
        ).to(dev)  # fmt: skip
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        xt = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
        if n_classes == 2:
            yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)[:, None]
            loss_fn = nn.BCEWithLogitsLoss()
        else:
            yt = torch.as_tensor(ytr, dtype=torch.long, device=dev)
            loss_fn = nn.CrossEntropyLoss()
        net.train()
        for _ in range(cfg.epochs):
            opt.zero_grad(set_to_none=True)
            loss_fn(net(xt), yt).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            z = net(torch.as_tensor(Xte, dtype=torch.float32, device=dev))
            p = torch.sigmoid(z[:, 0]) if n_classes == 2 else torch.softmax(z, -1)
    return p.cpu().double().numpy()


def mlp_oof_scores(
    X: ArrayLike, y: np.ndarray, folds, cfg: Optional[MLPProbeConfig] = None, seed: int = 0
) -> np.ndarray:
    """Fresh-refit 2-layer MLP probe (Linear-LayerNorm-ReLU-Dropout-Linear, AdamW weight decay, seed ensemble),
    out-of-fold over the given (group-disjoint) folds; every transform is fit inside the train fold."""
    cfg = cfg or MLPProbeConfig()
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    S = _fill_scores(len(y), classes)
    for f, (tr, te) in enumerate(folds):
        if len(np.unique(y[tr])) < len(classes):
            continue
        Ptr, Pte = _fold_transform(X, tr, te, cfg.pca_dim)
        S[te] = np.mean(
            [_train_mlp(Ptr, yi[tr], Pte, len(classes), cfg, seed + 1000 * f + s) for s in range(cfg.n_seeds)], 0
        )
    return S


def rel_perturbation(base: ArrayLike, defended: ArrayLike) -> np.ndarray:
    b, d = np.asarray(base, dtype=np.float64), np.asarray(defended, dtype=np.float64)
    return np.linalg.norm(d - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-12)


@torch.no_grad()
def next_token_kl(logits_base: ArrayLike, logits_defended: ArrayLike, chunk: int = 256) -> np.ndarray:
    """Per-row KL(p_base || p_defended) of next-token distributions (float32 log-softmax)."""
    lb, ld = torch.as_tensor(logits_base), torch.as_tensor(logits_defended)
    out = []
    for i in range(0, lb.shape[0], chunk):
        a = torch.log_softmax(lb[i : i + chunk].float(), -1)
        b = torch.log_softmax(ld[i : i + chunk].float().to(a.device), -1)
        out.append((a.exp() * (a - b)).sum(-1).clamp_min(0).cpu())
    return torch.cat(out).double().numpy() if out else np.zeros(0)


def compose_gated(base: Mapping[int, ArrayLike], defended: Mapping[int, ArrayLike], mask: np.ndarray) -> Dict[int, np.ndarray]:
    """Rows with ``mask`` take the defended states, the rest keep the base states (gated deployment)."""
    m = np.asarray(mask, dtype=bool)
    out = {}
    for r in defended:
        b, d = np.asarray(base[r]), np.asarray(defended[r])
        out[r] = np.where(m[:, None], d, b)
    return out


def _stats(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=np.float64)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"n": 0}
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.quantile(v, 0.95)), "n": int(v.size)}


def evaluate_representation_erasure(
    fit_states: Optional[Mapping[int, ArrayLike]],
    fit_y: Optional[np.ndarray],
    eval_base: Optional[Mapping[int, ArrayLike]],
    eval_defended: Mapping[int, ArrayLike],
    eval_y: np.ndarray,
    eval_groups: np.ndarray,
    *,
    fit_groups: Optional[np.ndarray] = None,
    steps: Optional[Sequence[int]] = None,
    retain_mask: Optional[np.ndarray] = None,
    kl: Optional[np.ndarray] = None,
    n_folds: int = 5,
    lams: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    mlp: bool = True,
    mlp_config: Optional[MLPProbeConfig] = None,
    seed: int = 0,
) -> dict:
    """Held-out (split B) per-step audit of an erasure arm.

    (a) transfer AUC of a probe fit on undefended split-A states, applied to defended (and base) B states;
    (b) fresh-refit ridge AUC and (c) fresh-refit 2-layer MLP AUC, group-disjoint k-fold OOF on defended B;
    (d) relative hidden perturbation ||h_def - h_base|| / ||h_base|| (all rows and ``retain_mask`` rows) and
        next-token KL(p_base || p_def) summaries (``kl`` per row, computed by the caller from final logits).
    """
    eval_y, eval_groups = np.asarray(eval_y), np.asarray(eval_groups)
    steps = sorted(eval_defended) if steps is None else [int(r) for r in steps]
    folds = make_group_folds(eval_y, eval_groups, n_folds, seed)
    out: Dict[str, Any] = {"n_eval": int(len(eval_y)), "n_folds": len(folds), "steps": {}}
    for r in steps:
        Xd = np.asarray(eval_defended[r], dtype=np.float64)
        rec: Dict[str, Any] = {"signal": linear_signal(Xd, eval_y)}
        if fit_states is not None and r in fit_states and fit_y is not None:
            probe = RidgeProbe(lams, seed=seed).fit(fit_states[r], fit_y, fit_groups)
            rec["transfer_auc"] = auc_score(probe.score(Xd), eval_y, score_classes=probe.classes)
            if eval_base is not None and r in eval_base:
                rec["transfer_auc_base"] = auc_score(probe.score(eval_base[r]), eval_y, score_classes=probe.classes)
        rec["refit_ridge_auc"] = auc_score(ridge_oof_scores(Xd, eval_y, folds, lams, eval_groups, seed), eval_y)
        if mlp:
            rec["refit_mlp_auc"] = auc_score(mlp_oof_scores(Xd, eval_y, folds, mlp_config, seed), eval_y)
        if eval_base is not None and r in eval_base:
            rp = rel_perturbation(eval_base[r], Xd)
            rec["rel_pert_all"] = _stats(rp)
            if retain_mask is not None:
                rec["rel_pert_retain"] = _stats(rp[np.asarray(retain_mask, dtype=bool)])
        out["steps"][r] = rec
    if kl is not None:
        kl = np.asarray(kl, dtype=np.float64)
        out["kl_all"] = _stats(kl)
        if retain_mask is not None:
            out["kl_retain"] = _stats(kl[np.asarray(retain_mask, dtype=bool)])
    return out
