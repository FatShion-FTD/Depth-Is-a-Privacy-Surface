"""Entity-grouped linear probing and cross-loop probe geometry analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ProbeResult:
    oof_auc: float
    oof_scores: np.ndarray
    direction: np.ndarray  # unit vector in original feature space
    best_c: float
    fold_aucs: list[float]


def fit_cv_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[int | str] | None = None,
    n_splits: int = 5,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    seed: int = 42,
) -> ProbeResult:
    """Fit L2-regularized linear probe with entity-grouped or stratified CV.

    Returns out-of-fold ROC-AUC (no leakage) and full-data normalized probe direction
    mapped back into the unscaled representation space.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D X, got shape {X.shape}")
    if len(np.unique(y)) < 2:
        raise ValueError("Need both positive and negative classes for linear probe")

    if groups is not None and len(np.unique(groups)) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups=groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))

    best_auc = -1.0
    best_c = float(c_grid[0])
    best_oof = np.zeros(len(y), dtype=np.float64)
    best_fold_aucs: list[float] = []

    for c_val in c_grid:
        oof = np.zeros(len(y), dtype=np.float64)
        fold_aucs: list[float] = []
        valid_c = True
        for tr_idx, va_idx in splits:
            if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[va_idx])) < 2:
                valid_c = False
                break
            use_dual = X[tr_idx].shape[1] > X[tr_idx].shape[0]
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=float(c_val),
                            solver="liblinear" if use_dual else "lbfgs",
                            dual=use_dual,
                            max_iter=500,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            )
            pipe.fit(X[tr_idx], y[tr_idx])
            probs = pipe.predict_proba(X[va_idx])[:, 1]
            oof[va_idx] = probs
            fold_aucs.append(float(roc_auc_score(y[va_idx], probs)))
        if not valid_c:
            continue
        auc = float(roc_auc_score(y, oof))
        if auc > best_auc:
            best_auc = auc
            best_c = float(c_val)
            best_oof = oof
            best_fold_aucs = fold_aucs

    # Fit full model at best_c to extract unit direction in raw representation space
    scaler = StandardScaler().fit(X)
    use_dual_full = X.shape[1] > X.shape[0]
    clf = LogisticRegression(
        C=best_c,
        solver="liblinear" if use_dual_full else "lbfgs",
        dual=use_dual_full,
        max_iter=500,
        class_weight="balanced",
        random_state=seed,
    ).fit(scaler.transform(X), y)
    scale = np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
    raw_w = clf.coef_[0] / scale
    norm = float(np.linalg.norm(raw_w))
    direction = (raw_w / norm) if norm > 1e-12 else raw_w

    return ProbeResult(
        oof_auc=best_auc,
        oof_scores=best_oof,
        direction=direction.astype(np.float32),
        best_c=best_c,
        fold_aucs=best_fold_aucs,
    )


def compute_direction_cosine_matrix(directions: dict[int, np.ndarray]) -> tuple[list[int], np.ndarray]:
    """Compute pairwise cosine similarity matrix across ordered loop steps."""
    steps = sorted(directions.keys())
    mat = np.zeros((len(steps), len(steps)), dtype=np.float32)
    vecs = []
    for s in steps:
        v = np.asarray(directions[s], dtype=np.float64)
        n = np.linalg.norm(v)
        vecs.append(v / n if n > 1e-12 else v)
    for i in range(len(steps)):
        for j in range(len(steps)):
            mat[i, j] = float(np.dot(vecs[i], vecs[j]))
    return steps, mat
