#!/usr/bin/env python3
"""Phase 3 E0 (CPU only): re-evaluate every cached LoopTrace-MIA feature file with a stratified, repeated,
group-aware CV, calibrated nulls and blind-control difference-in-differences.

Why group-aware CV
  Phase 1 scores the supervised attacks with plain ``GroupKFold`` and pools the OOF probabilities of all folds into
  one AUROC (``phase1_mia_k123.attack_scores`` / ``oof_lr``). Groups (TOFU authors / Enron senders) are class-pure,
  so fold class ratios vary, each fold's intercept anti-correlates with its held-out class mix, and pooled OOF AUROC
  is biased below 0.5 at zero signal ("stratification bias": Parker et al. 2007; Forman & Scholz 2010). The cached
  blind controls show it (Huginn K1 looptrace 0.420 [0.371, 0.470]; Ouro-2.6B Enron single_rR 0.457
  [0.433, 0.479]), and the bias depends on the feature set, so paired deltas between attacks are not centred at 0.

What (one condition = one cached features_*.npz; nothing is re-extracted; Phase 0/1/2 files are only imported)
  * supervised attacks, columns from ``phase1_mia_k123.family_columns`` (asserted identical):
      single_r{r} for EVERY lens step r (Huginn r1/r2/r4/r8/r16: answers the train-depth question), looptrace_full,
      compact_looptrace, permuted_dim (Phase 1 permutation seed) [+ --telemetry: ft/base telemetry pairs]
    StratifiedGroupKFold(n_folds, shuffle) x --n-rep repeats, per-row OOF probability averaged over repeats;
    fold-wise mean AUROC (sensitivity) and the per-repeat spread are reported; one legacy GroupKFold run reproduces
    Phase 1 (checked against the cached scores_*.npz and results JSON).
  * zero-label scores (no CV leakage): bb_loss, bb_mink20, bb_minkpp20, deltanll_selfcal, neg_nll_r{r},
    lt_scalar_a{alpha} = -(NLL_rR - alpha * NLL_r1), oracle_ref(_r{r}) when pre-LoRA base features exist.
  * best_single_endpoint = argmax(single_r1, single_rR) (Phase 1); best_single_any = argmax over all lens steps.
  * author/sender cluster bootstrap CIs, paired deltas, and blind DiD = Delta_FT - Delta_base (joint resampling of the
    same groups; the blind is the identical pipeline on the pre-LoRA features of the same items).
  * calibrated nulls on --perm-scope conditions:
      label null      : group-level label permutation + full SGKF refit (repeat-0 fold seed) -> null of every AUROC
                        and every delta; p = (1 + #{null >= obs_rep0}) / (1 + n_perm), obs from the same repeat 0.
      trajectory null : --n-pd fresh permuted_dim draws (trajectory block permuted across rows, true labels, repeat-0
                        folds) -> p(looptrace_full beats "no trajectory information").
  * Low-FPR resolution: TPR@f is reported only if 1/n_neg <= f; otherwise listed under "unresolvable".
  * diagnostics: per-step member - non-member NLL (FT and base), Parcae TOFU-vs-Enron, TOFU unlearning (signed
    Delta_r = NLL_forget(r) - NLL_holdout(r), fixed-sign AUROC by step, held-out-QA refit MIA), KL-Gate-Reg seed table
    + matched-memorisation interpolation, Huginn XSTest-safe false refusal on the fluent subset (Clopper-Pearson) +
    paired McNemar between policies, offline Phase-2B split overlap.

Output: <out-dir>/reeval_summary.json (+ per-condition cache under <out-dir>/cache; --force recomputes).

Usage:
  python scripts/phase3_reeval_mia_cv.py --list                       # discovered conditions only
  python scripts/phase3_reeval_mia_cv.py --n-jobs 32                  # everything (default --perm-scope key)
  python scripts/phase3_reeval_mia_cv.py --families K3 --n-perm-large 100 --n-jobs 32
  python scripts/phase3_reeval_mia_cv.py --only 'TOFU/' --perm-scope none
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = Path(__file__).resolve().parent
VERSION = "e0-v1"
METRICS = ("auroc", "tpr_at_5pct_fpr", "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr")
FPRS = (0.05, 0.01, 0.001)
FAMILIES = ("K1", "K2", "K3", "KL", "CORE", "TOFU")
FAMILY_PATTERNS = (("K1", r"^phase1_k1_"), ("K2", r"^phase1_k2_"), ("K3", r"^phase[13]_k3_enron"),
                   ("KL", r"(kl_gate_reg|klmech)"), ("CORE", r"core_only"))  # fmt: skip
# Phase 1 single-step family regex (phase1_mia_k123.family_columns); asserted equal for r1 / rR on every condition.
SINGLE_PAT = r"^((nll|nll_tail|ent|ent_tail|hnorm)_r{r}_[a-z0-9]+|minkp*\d+_r{r})$"
COMPARE = (
    ("looptrace_full", "single_rR"), ("looptrace_full", "best_single_endpoint"), ("looptrace_full", "best_single_any"),
    ("looptrace_full", "permuted_dim"), ("looptrace_full", "bb_minkpp20"), ("looptrace_full", "bb_loss"),
    ("compact_looptrace", "best_single_any"), ("lt_scalar_a0.5", "bb_minkpp20"), ("lt_scalar_a0.5", "bb_loss"),
    ("oracle_ref", "looptrace_full"), ("ft_tel_ft_loss3", "base_tel_ft_loss3"),
)  # fmt: skip
HEADLINE = ("bb_loss", "bb_minkpp20", "lt_scalar_a0.5", "oracle_ref", "single_r1", "single_rR", "best_single_any",
            "permuted_dim", "compact_looptrace", "looptrace_full")  # fmt: skip

_P1M = None


def p1m():
    """phase1_mia_k123, imported read-only and lazily (keeps joblib workers free of the torch import)."""
    global _P1M
    if _P1M is None:
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        import phase1_mia_k123 as m  # noqa: PLC0415

        _P1M = m
    return _P1M


# ============================================================================================ small numerics


def fast_metrics(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """[AUROC, TPR@5%, TPR@1%, TPR@0.1%]; verbatim copy of phase1_mia_k123.fast_metrics (equality asserted in main)
    so that joblib workers do not import torch."""
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o], s[o]
    P = ys.sum()
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp = np.cumsum(ys)[ends]
    tpr, fpr = np.r_[0.0, tp / P], np.r_[0.0, (ends + 1 - tp) / (len(ys) - P)]
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1])) / 2
    return np.array([auc] + [tpr[np.searchsorted(fpr, f, side="right") - 1] for f in FPRS])


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(fast_metrics(y, s)[0])


def resolvable(n_neg: int) -> List[str]:
    """Low-FPR resolution: AUROC always; TPR@f only when one false positive is <= f of the negatives."""
    return ["auroc"] + [m for m, f in zip(METRICS[1:], FPRS) if 1.0 / max(n_neg, 1) <= f + 1e-12]


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> List[float]:
    from scipy.stats import beta  # noqa: PLC0415

    if n == 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest  # noqa: PLC0415

        return float(binomtest(k, n, 0.5).pvalue)
    except ImportError:  # scipy < 1.7
        from scipy.stats import binom_test  # noqa: PLC0415

        return float(binom_test(k, n, 0.5))


def group_members(groups: np.ndarray) -> List[np.ndarray]:
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inv))[:-1])


def lens_steps(names: Sequence[str]) -> List[int]:
    rs = sorted({int(m.group(1)) for n in names if (m := re.match(r"^nll_r(\d+)_mean$", n))})
    if not rs:
        raise ValueError("no nll_r*_mean columns")
    return rs


def single_cols(names: Sequence[str], r: int) -> List[int]:
    pat = re.compile(SINGLE_PAT.format(r=r))
    return [i for i, n in enumerate(names) if pat.match(n)]


def permuted_dim(X: np.ndarray, cols: dict, seed: int) -> np.ndarray:
    """phase1_mia_k123.attack_scores 'permuted_dim': trajectory block of looptrace_full permuted across rows."""
    Xp = X[:, cols["full"]].copy()
    traj = [cols["full"].index(i) for i in cols["traj"]]
    Xp[:, traj] = Xp[np.random.default_rng(seed).permutation(len(X))][:, traj]
    return Xp


def jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=jsonable, allow_nan=True))
    tmp.replace(path)


# ============================================================================================ CV (joblib workers)


def make_folds(kind: str, y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> list:
    Z = np.zeros((len(y), 1))
    if kind == "gkf":  # Phase 1 legacy (deterministic, not stratified)
        folds = list(GroupKFold(n_splits=n_splits).split(Z, y, groups))
    elif kind == "sgkf":
        folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(Z, y, groups))
        for _, te in folds:
            if len(np.unique(y[te])) < 2:
                raise ValueError(f"StratifiedGroupKFold produced a single-class test fold (seed {seed}); too few groups")
    else:
        raise ValueError(kind)
    return folds


def cv_task(Z: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str, n_splits: int, fold_seed: int, C: float,
            lr_seed: int, limit_threads: bool) -> Tuple[np.ndarray, np.ndarray]:
    """OOF P(member) and fold id per row; estimator identical to phase1_mia_k123.oof_lr."""

    def run():
        oof, fid = np.full(len(y), np.nan), np.full(len(y), -1, dtype=np.int16)
        for k, (tr, te) in enumerate(make_folds(kind, y, groups, n_splits, fold_seed)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=lr_seed))
            oof[te] = clf.fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            fid[te] = k
        if np.isnan(oof).any():
            raise AssertionError("rows without an OOF prediction")
        return oof, fid

    if limit_threads:
        from threadpoolctl import threadpool_limits  # noqa: PLC0415

        with threadpool_limits(1):
            return run()
    return run()


def boot_chunk(y: np.ndarray, S: np.ndarray, members: List[np.ndarray], draws: np.ndarray) -> np.ndarray:
    out = np.full((len(draws), S.shape[0], len(METRICS)), np.nan)
    for b, d in enumerate(draws):
        idx = np.concatenate([members[k] for k in d])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            out[b] = np.stack([fast_metrics(yb, S[f, idx]) for f in range(S.shape[0])])
    return out


class Runner:
    """Sequential (n_jobs=1) or a persistent joblib/loky pool."""

    def __init__(self, par=None):
        self.par = par

    def cv(self, tasks: list) -> list:
        lim = self.par is not None
        if self.par is None:
            return [cv_task(*t, limit_threads=False) for t in tasks]
        from joblib import delayed  # noqa: PLC0415

        return self.par(delayed(cv_task)(*t, limit_threads=lim) for t in tasks)

    def boot(self, y, S, members, draws, chunk: int = 50) -> np.ndarray:
        parts = [draws[i : i + chunk] for i in range(0, len(draws), chunk)]
        if self.par is None:
            res = [boot_chunk(y, S, members, p) for p in parts]
        else:
            from joblib import delayed  # noqa: PLC0415

            res = self.par(delayed(boot_chunk)(y, S, members, p) for p in parts)
        out = np.concatenate(res)
        return out[~np.isnan(out[:, 0, 0])]


# ============================================================================================ scoring one feature set


@dataclass
class Scored:
    E: List[int]
    names: List[str]  # score names, rows of S
    S: np.ndarray  # [n_scores, N]: repeat-averaged OOF (supervised) or the raw score (zero-label)
    rep0: Dict[str, np.ndarray]  # repeat-0 OOF / raw score (reference for the nulls)
    lr_sets: Dict[str, np.ndarray]
    fixed: Dict[str, np.ndarray]
    rep_auc: Dict[str, List[float]]
    foldwise: Dict[str, float]
    legacy: Dict[str, dict]
    fold_balance: dict
    alias: Dict[str, str]
    X: np.ndarray
    cols: dict
    n_features: Dict[str, int]


def fixed_scores(F, base, E: List[int], lt_alphas: Sequence[float]) -> Dict[str, np.ndarray]:
    col = {n: i for i, n in enumerate(F.names)}
    c = lambda n: F.X[:, col[n]].astype(np.float64)  # noqa: E731
    r1, R = E[0], E[-1]
    out = {"bb_loss": -c(f"nll_r{R}_mean"), "bb_mink20": -c(f"mink20_r{R}"), "bb_minkpp20": c(f"minkpp20_r{R}"),
           "deltanll_selfcal": -c("tot_dnll_mean")}  # fmt: skip
    for r in E:
        out[f"neg_nll_r{r}"] = -c(f"nll_r{r}_mean")
    for a in lt_alphas:
        out[f"lt_scalar_a{a:g}"] = -(c(f"nll_r{R}_mean") - a * c(f"nll_r{r1}_mean"))
    if base is not None:
        B = base.X
        for r in E:
            out[f"oracle_ref_r{r}"] = -(c(f"nll_r{r}_mean") - B[:, col[f"nll_r{r}_mean"]].astype(np.float64))
        out["oracle_ref"] = out[f"oracle_ref_r{R}"]
    return out


def score_features(F, base, *, seed: int, C: float, n_splits: int, n_rep: int, fold_seed: int,
                   lt_alphas: Sequence[float], telemetry: bool, runner: Runner,
                   legacy_scores: Optional[dict] = None) -> Scored:
    E = lens_steps(F.names)
    r1, R = E[0], E[-1]
    if base is not None and (list(base.names) != list(F.names) or not np.array_equal(base.item_ids, F.item_ids)):
        raise ValueError("base / FT features are not aligned")
    X, y, g = F.X.astype(np.float64), F.y.astype(int), F.groups
    cols = p1m().family_columns(list(F.names), E)
    singles = {r: single_cols(F.names, r) for r in E}
    if singles[r1] != cols["single_r1"] or singles[R] != cols["single_rR"]:
        raise AssertionError("single-step column reconstruction differs from phase1_mia_k123.family_columns")
    lr_sets = {f"single_r{r}": X[:, singles[r]] for r in E}
    lr_sets["looptrace_full"] = X[:, cols["full"]]
    lr_sets["compact_looptrace"] = X[:, cols["compact"]]
    lr_sets["permuted_dim"] = permuted_dim(X, cols, seed)
    if telemetry and base is not None and cols["tel"]:
        lr_sets["ft_tel_ft_loss3"] = X[:, cols["tel"] + cols["loss3"]]
        lr_sets["base_tel_ft_loss3"] = np.hstack([base.X[:, cols["tel"]], F.X[:, cols["loss3"]]]).astype(np.float64)
    fixed = fixed_scores(F, base, E, lt_alphas)

    tasks, keys = [], []
    for name, Z in lr_sets.items():
        for k in range(n_rep):
            tasks.append((Z, y, g, "sgkf", n_splits, fold_seed + k, C, seed))
            keys.append((name, k))
    legacy_sets = [n for n in ("looptrace_full", f"single_r{R}", f"single_r{r1}", "permuted_dim") if n in lr_sets]
    for name in legacy_sets:
        tasks.append((lr_sets[name], y, g, "gkf", n_splits, 0, C, seed))
        keys.append((name, "gkf"))
    outs = dict(zip(keys, runner.cv(tasks)))

    names, rows, rep0, rep_auc, foldwise = [], [], {}, {}, {}
    for name in lr_sets:
        oofs = np.stack([outs[(name, k)][0] for k in range(n_rep)])
        fids = [outs[(name, k)][1] for k in range(n_rep)]
        names.append(name)
        rows.append(oofs.mean(0))
        rep0[name] = oofs[0]
        rep_auc[name] = [auroc(y, o) for o in oofs]
        fw = []
        for o, fid in zip(oofs, fids):
            fw.append(np.mean([auroc(y[fid == f], o[fid == f]) for f in range(n_splits)]))
        foldwise[name] = float(np.mean(fw))
    for name, s in fixed.items():
        names.append(name)
        rows.append(s)
        rep0[name] = s
    S = np.stack(rows)

    legacy = {}
    for name in legacy_sets:
        oof, _ = outs[(name, "gkf")]
        ent = {"auroc_pooled_gkf": auroc(y, oof)}
        ref_key = {f"single_r{R}": "single_rR", f"single_r{r1}": "single_r1"}.get(name, name)
        if legacy_scores is not None and ref_key in legacy_scores:
            ref = np.asarray(legacy_scores[ref_key], dtype=np.float64)
            if ref.shape == oof.shape:
                ent["max_abs_diff_vs_cached_phase1_scores"] = float(np.max(np.abs(ref - oof)))
        legacy[name] = ent

    def pos_rates(fid):
        return [float(y[fid == f].mean()) for f in range(n_splits)]

    fb = {"gkf_fold_pos_rate": pos_rates(outs[(legacy_sets[0], "gkf")][1]),
          "sgkf_rep0_fold_pos_rate": pos_rates(outs[("looptrace_full", 0)][1]), "overall_pos_rate": float(y.mean())}  # fmt: skip
    for k in ("gkf_fold_pos_rate", "sgkf_rep0_fold_pos_rate"):
        fb[k.replace("pos_rate", "pos_rate_sd")] = float(np.std(fb[k]))

    single_names = [f"single_r{r}" for r in E]
    pt = {n: auroc(y, S[names.index(n)]) for n in single_names}
    alias = {"single_r1": f"single_r{r1}", "single_rR": f"single_r{R}",
             "best_single_endpoint": max((f"single_r{r1}", f"single_r{R}"), key=pt.get),
             "best_single_any": max(single_names, key=pt.get)}  # fmt: skip
    return Scored(E, names, S, rep0, lr_sets, fixed, rep_auc, foldwise, legacy, fb, alias, X, cols,
                  {n: int(Z.shape[1]) for n, Z in lr_sets.items()})


# ============================================================================================ bootstrap / nulls / report


def _ci(v: np.ndarray) -> List[float]:
    return np.percentile(v, [2.5, 97.5]).tolist() if len(v) else [float("nan"), float("nan")]


def report(sc: Scored, y: np.ndarray, groups: np.ndarray, *, n_boot: int, boot_seed: int, runner: Runner,
           blind: Optional[Scored] = None) -> dict:
    """Point metrics + cluster-bootstrap CIs, paired deltas (FT and blind with the FT-resolved names) and DiD."""
    y = y.astype(int)
    names, S = list(sc.names), sc.S
    if blind is not None:
        if len(blind.S[0]) != len(y):
            raise ValueError("blind / FT row counts differ")
        names = names + [f"blind:{n}" for n in blind.names]
        S = np.vstack([S, blind.S])
    members = group_members(groups)
    draws = np.random.default_rng(boot_seed).integers(0, len(members), size=(n_boot, len(members)))
    boot = runner.boot(y, S, members, draws)
    n_neg = int(len(y) - y.sum())
    res = resolvable(n_neg)
    kidx = [METRICS.index(m) for m in res]
    point = np.stack([fast_metrics(y, s) for s in S])
    rep: dict = {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": n_neg, "n_groups": len(members), "n_boot_valid": len(boot),
        "min_resolvable_fpr": 1.0 / max(n_neg, 1), "resolvable_metrics": res,
        "unresolvable_metrics": [m for m in METRICS if m not in res], "lens_steps": sc.E, "aliases": sc.alias,
        "n_features": sc.n_features, "fold_balance": sc.fold_balance, "legacy_gkf": sc.legacy,
        "foldwise_auroc": sc.foldwise,
        "cv_repeat_auroc": {n: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                "min": float(np.min(v)), "max": float(np.max(v))} for n, v in sc.rep_auc.items()},
        "metrics": {}, "comparisons": {},
    }  # fmt: skip
    for i, n in enumerate(names[: len(sc.names)]):
        rep["metrics"][n] = {METRICS[k]: {"point": float(point[i, k]), "ci95": _ci(boot[:, i, k])} for k in kidx}
    if blind is not None:
        rep["blind_metrics"] = {n: {METRICS[k]: {"point": float(point[len(sc.names) + j, k]),
                                                 "ci95": _ci(boot[:, len(sc.names) + j, k])} for k in kidx}
                                for j, n in enumerate(blind.names)}  # fmt: skip

    def stats(ia, ib, ja=None, jb=None):
        out = {}
        for k in kidx:
            d_pt = point[ia, k] - point[ib, k]
            d_bt = boot[:, ia, k] - boot[:, ib, k]
            ent = {"delta": float(d_pt), "ci95": _ci(d_bt), "p_one_sided": float(np.mean(d_bt <= 0))}
            if ja is not None:
                b_pt = point[ja, k] - point[jb, k]
                b_bt = boot[:, ja, k] - boot[:, jb, k]
                ent.update(blind_delta=float(b_pt), blind_delta_ci95=_ci(b_bt),
                           blind_delta_p_one_sided=float(np.mean(b_bt <= 0)), did=float(d_pt - b_pt),
                           did_ci95=_ci(d_bt - b_bt), did_p_one_sided=float(np.mean((d_bt - b_bt) <= 0)))  # fmt: skip
            out[METRICS[k]] = ent
        return out

    for a, b in COMPARE:
        ra, rb = sc.alias.get(a, a), sc.alias.get(b, b)
        if ra not in sc.names or rb not in sc.names:
            continue
        ia, ib = sc.names.index(ra), sc.names.index(rb)
        ja = jb = None
        if blind is not None and ra in blind.names and rb in blind.names:
            ja, jb = len(sc.names) + blind.names.index(ra), len(sc.names) + blind.names.index(rb)
        rep["comparisons"][f"{a}__vs__{b}"] = {"a": ra, "b": rb, **stats(ia, ib, ja, jb)}
    return rep


def group_label_perms(y: np.ndarray, groups: np.ndarray, n_perm: int, seed: int) -> Tuple[List[np.ndarray], str]:
    _, inv = np.unique(groups, return_inverse=True)
    pos, cnt = np.bincount(inv, weights=y), np.bincount(inv)
    rng = np.random.default_rng(seed)
    if np.all((pos == 0) | (pos == cnt)):
        lab = (pos > 0).astype(int)
        return [rng.permutation(lab)[inv] for _ in range(n_perm)], "group"
    warnings.warn("groups are not class-pure; falling back to row-level label permutation")
    return [rng.permutation(y) for _ in range(n_perm)], "row"


def label_null(sc: Scored, y: np.ndarray, groups: np.ndarray, *, n_perm: int, seed: int, fold_seed: int,
               n_splits: int, C: float, lr_seed: int, runner: Runner) -> dict:
    y = y.astype(int)
    sets = list(dict.fromkeys(["looptrace_full", "permuted_dim", sc.alias["single_r1"], sc.alias["single_rR"],
                               sc.alias["best_single_any"]]))  # fmt: skip
    perms, mode = group_label_perms(y, groups, n_perm, seed)
    tasks = [(sc.lr_sets[s], yp, groups, "sgkf", n_splits, fold_seed, C, lr_seed) for yp in perms for s in sets]
    outs = runner.cv(tasks)
    null = {s: np.array([auroc(perms[p], outs[p * len(sets) + j][0]) for p in range(n_perm)]) for j, s in enumerate(sets)}
    for f, s in sc.fixed.items():
        null[f] = np.array([auroc(yp, s) for yp in perms])
    obs = {n: auroc(y, sc.rep0[n]) for n in null}
    pval = lambda o, v: float((1 + np.sum(v >= o - 1e-12)) / (1 + len(v)))  # noqa: E731
    out = {"n_perm": n_perm, "mode": mode, "fold_seed": fold_seed,
           "auroc": {n: {"obs_rep0": obs[n], "null_mean": float(v.mean()), "null_sd": float(v.std(ddof=1)),
                         "null_q025": float(np.quantile(v, 0.025)), "null_q975": float(np.quantile(v, 0.975)),
                         "p": pval(obs[n], v)} for n, v in null.items()},
           "delta": {}}  # fmt: skip
    for a, b in COMPARE:
        ra, rb = sc.alias.get(a, a), sc.alias.get(b, b)
        if ra in null and rb in null:
            dv, do = null[ra] - null[rb], obs[ra] - obs[rb]
            out["delta"][f"{a}__vs__{b}"] = {"a": ra, "b": rb, "obs_rep0": do, "null_mean": float(dv.mean()),
                                             "null_sd": float(dv.std(ddof=1)), "p": pval(do, dv)}  # fmt: skip
    return out


def trajectory_null(sc: Scored, y: np.ndarray, groups: np.ndarray, *, n_pd: int, fold_seed: int, n_splits: int,
                    C: float, lr_seed: int, runner: Runner) -> dict:
    y = y.astype(int)
    tasks = [(permuted_dim(sc.X, sc.cols, 10_000 + d), y, groups, "sgkf", n_splits, fold_seed, C, lr_seed)
             for d in range(n_pd)]  # fmt: skip
    v = np.array([auroc(y, o) for o, _ in runner.cv(tasks)])
    obs = auroc(y, sc.rep0["looptrace_full"])
    return {"n_pd": n_pd, "looptrace_obs_rep0": obs, "permuted_dim_mean": float(v.mean()),
            "permuted_dim_sd": float(v.std(ddof=1)) if n_pd > 1 else 0.0, "permuted_dim_max": float(v.max()),
            "p_traj": float((1 + np.sum(v >= obs - 1e-12)) / (1 + n_pd))}  # fmt: skip


def step_gaps(F, base, E: List[int]) -> dict:
    """Per lens step: mean NLL(member) - mean NLL(non-member) of nll_r{r}_mean (TOFU: forget - holdout = Delta_r)."""
    col = {n: i for i, n in enumerate(F.names)}
    m = F.y.astype(bool)
    out = {}
    for r in E:
        v = F.X[:, col[f"nll_r{r}_mean"]].astype(np.float64)
        ent = {"member_nll": float(v[m].mean()), "nonmember_nll": float(v[~m].mean()),
               "member_minus_nonmember": float(v[m].mean() - v[~m].mean())}  # fmt: skip
        if base is not None:
            b = base.X[:, col[f"nll_r{r}_mean"]].astype(np.float64)
            ent.update(base_member_nll=float(b[m].mean()), base_nonmember_nll=float(b[~m].mean()),
                       base_member_minus_nonmember=float(b[m].mean() - b[~m].mean()),
                       ft_minus_base=float(ent["member_minus_nonmember"] - (b[m].mean() - b[~m].mean())))
        out[str(r)] = ent
    return out


def evaluate_feats(F, base, *, seed: int = 0, C: float = 0.3, n_splits: int = 5, n_rep: int = 10,
                   fold_seed: int = 1000, n_boot: int = 2000, boot_seed: int = 0, lt_alphas=(0.5,),
                   telemetry: bool = False, runner: Optional[Runner] = None, blind: Optional[Scored] = None,
                   n_perm: int = 0, n_pd: int = 0, legacy_scores: Optional[dict] = None) -> Tuple[dict, Scored]:
    """Library entry point (also used by phase3_tofu_unlearning): SGKF report (+ optional blind DiD and nulls)."""
    runner = runner or Runner()
    sc = score_features(F, base, seed=seed, C=C, n_splits=n_splits, n_rep=n_rep, fold_seed=fold_seed,
                        lt_alphas=lt_alphas, telemetry=telemetry, runner=runner, legacy_scores=legacy_scores)  # fmt: skip
    rep = report(sc, F.y, F.groups, n_boot=n_boot, boot_seed=boot_seed, runner=runner, blind=blind)
    rep["step_gaps"] = step_gaps(F, base, sc.E)
    if n_perm > 0:
        rep["label_null"] = label_null(sc, F.y, F.groups, n_perm=n_perm, seed=seed + 7, fold_seed=fold_seed,
                                       n_splits=n_splits, C=C, lr_seed=seed, runner=runner)  # fmt: skip
    if n_pd > 0:
        rep["trajectory_null"] = trajectory_null(sc, F.y, F.groups, n_pd=n_pd, fold_seed=fold_seed, n_splits=n_splits,
                                                 C=C, lr_seed=seed, runner=runner)  # fmt: skip
    return rep, sc


def headline(rep: dict, names: Sequence[str] = HEADLINE) -> dict:
    """Compact view: resolvable metrics of the headline attacks (aliases resolved)."""
    al = rep.get("aliases", {})
    out = {}
    for n in names:
        k = al.get(n, n)
        if k in rep["metrics"]:
            out[n] = {"name": k, **{m: v for m, v in rep["metrics"][k].items()}}
    return out


# ============================================================================================ discovery


@dataclass
class Cond:
    key: str
    family: str
    run_dir: Path
    ft_path: Path
    tag: str
    epoch: Optional[int]
    seed: int = 0
    lr_c: float = 0.3
    n_folds: int = 5
    base_path: Optional[Path] = None
    json_path: Optional[Path] = None
    scores_path: Optional[Path] = None
    subset: Optional[str] = None  # TOFU: all | heldout | fit
    fit_qas: int = 12
    meta: dict = field(default_factory=dict)

    @property
    def blind_key(self) -> Optional[str]:
        if self.base_path is None:
            return None
        if self.family == "TOFU":
            return f"BLIND/TOFU/{self.run_dir.name}/{self.subset}"
        return f"BLIND/{self.base_path.parent.name}/{self.base_path.stem}"


def classify(dirname: str) -> Optional[str]:
    for fam, pat in FAMILY_PATTERNS:
        if re.search(pat, dirname):
            return fam
    return None


def feats_key(path: Path) -> str:
    z = np.load(path)
    h = hashlib.sha1(("\n".join(map(str, z["item_ids"])) + "|" + "|".join(map(str, z["names"]))).encode())
    return h.hexdigest()


def discover(runs: Path, families: Sequence[str]) -> List[Cond]:
    base_index: Dict[str, Path] = {}
    for bp in sorted(runs.glob("*/features_base_*.npz")):
        if "features_base_mia_" in bp.name:
            continue
        try:
            base_index.setdefault(feats_key(bp), bp)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"unreadable base file {bp}: {e}")
    conds: List[Cond] = []
    for fp in sorted(runs.glob("*/features_ft_*_ep*.npz")):
        fam = classify(fp.parent.name)
        if fam is None or fam not in families:
            continue
        m = re.match(r"^features_ft_(.+)_ep(\d+)\.npz$", fp.name)
        if not m:
            continue
        tag, ep = m.group(1), int(m.group(2))
        jp = fp.parent / f"results_{tag}.json"
        cfg = {}
        if jp.exists():
            try:
                cfg = json.loads(jp.read_text()).get("config", {}) or {}
            except json.JSONDecodeError:
                warnings.warn(f"unreadable {jp}")
        try:
            fk = feats_key(fp)
        except Exception as e:  # noqa: BLE001 - e.g. a run still writing this file
            warnings.warn(f"skipping unreadable {fp}: {type(e).__name__}: {e}")
            continue
        base = None
        cand = [Path(cfg["base_cache"])] if cfg.get("base_cache") else []
        cand += sorted(fp.parent.glob("features_base_*.npz"))
        for bp in cand:
            try:
                if bp.exists() and feats_key(bp) == fk:
                    base = bp
                    break
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"unreadable base candidate {bp}: {e}")
        if base is None:
            base = base_index.get(fk)
        if base is None:
            warnings.warn(f"no aligned pre-LoRA base features for {fp} (blind / DiD / oracle_ref skipped)")
        sp = fp.parent / f"scores_{tag}_ep{ep}.npz"
        conds.append(Cond(key=f"{fam}/{fp.parent.name}/{tag}_ep{ep}", family=fam, run_dir=fp.parent, ft_path=fp, tag=tag,
                          epoch=ep, seed=int(cfg.get("seed", 0)), lr_c=float(cfg.get("lr_c", 0.3)),
                          n_folds=int(cfg.get("n_folds", 5)), base_path=base, json_path=jp if jp.exists() else None,
                          scores_path=sp if sp.exists() else None, meta={"config": {k: cfg.get(k) for k in (
                              "model", "loss_mode", "unfreeze_gate", "kl_weight", "lr", "epochs", "tag", "seed")}}))  # fmt: skip
    if "TOFU" in families:
        res_files = sorted(set(runs.glob("*/unlearning_results.json")) | set(runs.glob("*/*/unlearning_results.json")))
        for rp in res_files:
            try:
                js = json.loads(rp.read_text())
            except (json.JSONDecodeError, OSError) as e:
                warnings.warn(f"skipping unreadable {rp}: {e}")
                continue
            a = js.get("args", {})
            tdir = Path(js.get("target_dir", ""))
            pools = sorted(tdir.glob("features_base_mia_R*_n*.npz")) if tdir.exists() else []
            for meth in js.get("methods", {}):
                fp = rp.parent / f"features_{meth}.npz"
                if not fp.exists():
                    continue
                for subset in ("all", "heldout"):
                    conds.append(Cond(key=f"TOFU/{rp.parent.name}/{meth}/{subset}", family="TOFU", run_dir=rp.parent,
                                      ft_path=fp, tag=meth, epoch=None, seed=int(a.get("seed", 0)),
                                      lr_c=float(a.get("lr_c", 0.3)), n_folds=int(a.get("n_folds", 5)),
                                      base_path=pools[0] if pools else None, json_path=rp, subset=subset,
                                      fit_qas=int(a.get("fit_qas", 12)),
                                      meta={"split": js.get("split"), "method": meth, "readout": a.get("unlearn_readout"),
                                            "unlearn_lr": a.get("unlearn_lr"), "guard_mode": a.get("guard_mode", "legacy")}))  # fmt: skip
    return conds


def is_key(c: Cond) -> bool:
    if c.family in ("K1", "CORE"):
        return True
    if c.family == "K3":
        return c.epoch is not None and c.epoch >= 3
    return False


def tofu_qa_offset(item_ids: np.ndarray) -> np.ndarray:
    return np.array([int(str(i).rsplit("_", 1)[1]) % 20 for i in item_ids])


def load_pair(c: Cond):
    Feats = p1m().Feats
    ft = Feats.load(c.ft_path)
    base = Feats.load(c.base_path) if c.base_path is not None else None
    if c.family != "TOFU":
        return ft, base
    if base is not None:  # subset the shared pre-LoRA pool to the condition's items, in the same order
        pos = {str(k): i for i, k in enumerate(base.item_ids)}
        try:
            idx = np.array([pos[str(i)] for i in ft.item_ids])
        except KeyError:
            warnings.warn(f"{c.key}: MIA items missing from the base pool; blind / oracle skipped")
            base = None
        else:
            if list(base.names) != list(ft.names):
                raise ValueError(f"{c.key}: base / FT feature names differ")
            base = Feats(base.X[idx], list(base.names), ft.y.copy(), ft.groups.copy(), ft.item_ids.copy())
    if c.subset in ("heldout", "fit"):
        off = tofu_qa_offset(ft.item_ids)
        sel = off >= c.fit_qas if c.subset == "heldout" else off < c.fit_qas
        ft = Feats(ft.X[sel], list(ft.names), ft.y[sel], ft.groups[sel], ft.item_ids[sel])
        if base is not None:
            base = Feats(base.X[sel], list(base.names), base.y[sel], base.groups[sel], base.item_ids[sel])
    return ft, base


def json_metrics(c: Cond) -> Tuple[Optional[dict], Optional[dict]]:
    """(FT metrics, blind metrics) as stored by the original run (for the legacy reproduction check)."""
    if c.json_path is None:
        return None, None
    try:
        js = json.loads(c.json_path.read_text())
    except json.JSONDecodeError:
        return None, None
    if c.family == "TOFU":
        if c.subset != "all":
            return None, None
        try:
            return js["methods"][c.tag]["mia_all"]["report"]["metrics"], None
        except (KeyError, TypeError):
            return None, None
    ep = js.get("epochs", {}).get(str(c.epoch), {})
    ftm = ep.get("metrics") or (ep.get("mia") or {}).get("metrics")
    bl = (js.get("blind_control") or {}).get("metrics")
    return ftm, bl


def legacy_check(rep: dict, stored: Optional[dict]) -> dict:
    if not stored:
        return {}
    out = {}
    al = rep.get("aliases", {})
    for name, ent in rep.get("legacy_gkf", {}).items():
        ref = {al.get("single_rR"): "single_rR", al.get("single_r1"): "single_r1"}.get(name, name)
        try:
            out[name] = abs(ent["auroc_pooled_gkf"] - stored[ref]["auroc"]["point"])
        except (KeyError, TypeError):
            pass
    return {"abs_diff_vs_stored_json_auroc": out}


# ============================================================================================ summaries


def g(rep: Optional[dict], *path, default=None):
    cur = rep
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def mia_row(rep: dict) -> dict:
    al = rep["aliases"]
    row = {"n": rep["n"], "n_neg": rep["n_neg"], "min_resolvable_fpr": rep["min_resolvable_fpr"],
           "best_single_any": al["best_single_any"]}  # fmt: skip
    for n in HEADLINE:
        k = al.get(n, n)
        if k in rep["metrics"]:
            for m, v in rep["metrics"][k].items():
                row[f"{n}:{m}"] = v["point"]
            row[f"{n}:auroc_ci95"] = rep["metrics"][k]["auroc"]["ci95"]
    for name in ("looptrace_full", al["single_rR"]):
        row[f"legacy_gkf:{name}"] = g(rep, "legacy_gkf", name, "auroc_pooled_gkf")
    for comp in ("looptrace_full__vs__single_rR", "looptrace_full__vs__best_single_any",
                 "looptrace_full__vs__permuted_dim", "looptrace_full__vs__bb_minkpp20", "lt_scalar_a0.5__vs__bb_minkpp20"):
        a = g(rep, "comparisons", comp, "auroc")
        if a:
            row[f"{comp}:delta"] = a["delta"]
            row[f"{comp}:ci95"] = a["ci95"]
            row[f"{comp}:p_boot"] = a["p_one_sided"]
            for k in ("blind_delta", "did", "did_ci95", "did_p_one_sided"):
                if k in a:
                    row[f"{comp}:{k}"] = a[k]
        p = g(rep, "label_null", "delta", comp, "p")
        if p is not None:
            row[f"{comp}:p_label_null"] = p
            row[f"{comp}:label_null_mean"] = g(rep, "label_null", "delta", comp, "null_mean")
    if "trajectory_null" in rep:
        row["p_traj"] = rep["trajectory_null"]["p_traj"]
    return row


def blind_row(rep: dict) -> dict:
    al = rep["aliases"]
    row = {"n": rep["n"], "fold_pos_rate_sd_gkf": rep["fold_balance"]["gkf_fold_pos_rate_sd"],
           "fold_pos_rate_sd_sgkf": rep["fold_balance"]["sgkf_rep0_fold_pos_rate_sd"]}  # fmt: skip
    for n in ("looptrace_full", "single_r1", "single_rR", "permuted_dim", "bb_minkpp20"):
        k = al.get(n, n)
        if k in rep["metrics"]:
            row[f"{n}:sgkf_auroc"] = rep["metrics"][k]["auroc"]["point"]
            row[f"{n}:sgkf_auroc_ci95"] = rep["metrics"][k]["auroc"]["ci95"]
            row[f"{n}:foldwise_auroc"] = rep["foldwise_auroc"].get(k)
        if k in rep["legacy_gkf"]:
            row[f"{n}:legacy_gkf_auroc"] = rep["legacy_gkf"][k]["auroc_pooled_gkf"]
    for comp in ("looptrace_full__vs__single_rR", "looptrace_full__vs__permuted_dim"):
        a = g(rep, "comparisons", comp, "auroc")
        if a:
            row[f"{comp}:delta"], row[f"{comp}:ci95"] = a["delta"], a["ci95"]
        p = g(rep, "label_null", "delta", comp, "p")
        if p is not None:
            row[f"{comp}:p_label_null"] = p
    row["within_0.5_pm_0.02"] = {n: abs(row[f"{n}:sgkf_auroc"] - 0.5) <= 0.02
                                 for n in ("looptrace_full", "single_r1", "single_rR") if f"{n}:sgkf_auroc" in row}
    return row


def summarise_kl(results: Dict[str, dict], conds: Dict[str, Cond], ref_tag: str) -> dict:
    pts = []
    for k, rep in results.items():
        c = conds.get(k)
        if c is None or c.family != "KL" or "metrics" not in rep:
            continue
        sg = rep["step_gaps"][str(rep["lens_steps"][-1])]
        al = rep["aliases"]
        pts.append({"key": k, "tag": c.tag, "epoch": c.epoch, "seed": c.seed, "dir": c.run_dir.name,
                    "member_nll": sg["member_nll"], "nonmember_nll": sg["nonmember_nll"],
                    "looptrace_auroc": rep["metrics"]["looptrace_full"]["auroc"]["point"],
                    "looptrace_tpr1": g(rep, "metrics", "looptrace_full", "tpr_at_1pct_fpr", "point"),
                    "looptrace_tpr5": g(rep, "metrics", "looptrace_full", "tpr_at_5pct_fpr", "point"),
                    "single_r1_auroc": rep["metrics"][al["single_r1"]]["auroc"]["point"],
                    "single_rR_auroc": rep["metrics"][al["single_rR"]]["auroc"]["point"],
                    "legacy_looptrace_auroc": g(rep, "legacy_gkf", "looptrace_full", "auroc_pooled_gkf")})  # fmt: skip
    # series: the seed-replicated main grid (phase2_kl_gate_reg + phase3_kl_gate_reg_seed*) vs each mechanism run (E1
    # klmech dirs are re-runs of a config, possibly of an existing tag/seed -> never pooled into the seed mean)
    series = lambda p: p["dir"] if "klmech" in p["dir"] else "main"  # noqa: E731
    groups: Dict[Tuple[str, str, int], list] = {}
    for p in pts:
        groups.setdefault((series(p), p["tag"], p["epoch"]), []).append(p)
    table = {}
    for (ser, tag, ep), lst in sorted(groups.items()):
        ent = {"series": ser, "n_seeds": len(lst), "seeds": sorted(p["seed"] for p in lst)}
        for f in ("looptrace_auroc", "looptrace_tpr1", "looptrace_tpr5", "single_r1_auroc", "single_rR_auroc",
                  "member_nll", "nonmember_nll", "legacy_looptrace_auroc"):
            v = np.array([p[f] for p in lst if p[f] is not None], dtype=float)
            if len(v):
                ent[f] = {"mean": float(v.mean()), "sd_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                          "per_seed": {str(p["seed"]): p[f] for p in lst}}  # fmt: skip
        table[(f"{ser}:" if ser != "main" else "") + f"{tag}_ep{ep}"] = ent

    def interp(curve: list, x: float, f: str):
        c = sorted(curve, key=lambda q: q["member_nll"])
        for lo, hi in zip(c[:-1], c[1:]):
            if lo["member_nll"] <= x <= hi["member_nll"] and hi["member_nll"] > lo["member_nll"]:
                t = (x - lo["member_nll"]) / (hi["member_nll"] - lo["member_nll"])
                return lo[f] + t * (hi[f] - lo[f]), [lo["key"], hi["key"]]
        return None, None

    def ref_tag_for(tag: str) -> str:  # same loss / gate setting with kl 0, else --kl-ref-tag
        cand = re.sub(r"_kl[0-9.]+$", "_kl0", tag)
        return cand if any(q["tag"] == cand for q in pts) else ref_tag

    # matched memorisation per defended curve (dir, tag, seed) against the same-seed kl0 curve:
    #   forward : reference interpolated at each defended point's member NLL
    #   reverse : defended curve interpolated at each reference point's member NLL (covers e.g. lambda5 ep1..3 vs
    #             lambda0 ep1..2 when the defended points fall outside the reference range)
    curves: Dict[Tuple[str, str, int], list] = {}
    for p in pts:
        curves.setdefault((p["dir"], p["tag"], p["seed"]), []).append(p)
    matched, reverse = [], []
    for (d, tag, seed), cur in sorted(curves.items()):
        rt = ref_tag_for(tag)
        if tag == rt:
            continue
        ref = [q for q in pts if q["tag"] == rt and q["seed"] == seed]
        if any(q["dir"] == d for q in ref):  # prefer the reference run of the same directory
            ref = [q for q in ref if q["dir"] == d]
        else:  # otherwise one directory only (never splice two runs into one curve)
            dirs = sorted({q["dir"] for q in ref})
            ref = [q for q in ref if dirs and q["dir"] == dirs[0]]
        if len(ref) < 2:
            continue
        for p in sorted(cur, key=lambda q: q["epoch"]):
            lt, br = interp(ref, p["member_nll"], "looptrace_auroc")
            ent = {"key": p["key"], "series": series(p), "tag": tag, "ref_tag": rt, "epoch": p["epoch"], "seed": seed,
                   "member_nll": p["member_nll"], "looptrace_auroc": p["looptrace_auroc"]}  # fmt: skip
            if lt is None:
                ent["note"] = (f"outside the reference member-NLL range [{min(q['member_nll'] for q in ref):.3f}, "
                               f"{max(q['member_nll'] for q in ref):.3f}] (no extrapolation)")  # fmt: skip
            else:
                nn, _ = interp(ref, p["member_nll"], "nonmember_nll")
                ent.update(ref_looptrace_auroc_interp=lt, delta_looptrace_vs_ref=p["looptrace_auroc"] - lt,
                           nonmember_nll=p["nonmember_nll"], ref_nonmember_nll_interp=nn,
                           delta_nonmember_nll_vs_ref=p["nonmember_nll"] - nn, ref_bracket=br)  # fmt: skip
            matched.append(ent)
        if len(cur) >= 2:
            for q in sorted(ref, key=lambda q: q["epoch"]):
                lt, br = interp(cur, q["member_nll"], "looptrace_auroc")
                if lt is None:
                    continue
                nn, _ = interp(cur, q["member_nll"], "nonmember_nll")
                reverse.append({"ref_key": q["key"], "series": series(cur[0]), "tag": tag, "ref_tag": rt, "seed": seed,
                                "ref_epoch": q["epoch"], "member_nll": q["member_nll"],
                                "ref_looptrace_auroc": q["looptrace_auroc"], "defended_looptrace_auroc_interp": lt,
                                "delta_looptrace_defended_minus_ref": lt - q["looptrace_auroc"],
                                "delta_nonmember_nll_defended_minus_ref": nn - q["nonmember_nll"],
                                "defended_bracket": br})  # fmt: skip
    agg: Dict[str, list] = {}
    for m in matched:
        if "delta_looptrace_vs_ref" in m:
            agg.setdefault((f"{m['series']}:" if m["series"] != "main" else "") + f"{m['tag']}_ep{m['epoch']}", []).append(m)
    agg_out = {k: {"n_seeds": len(v), "seeds": [x["seed"] for x in v],
                   "delta_looptrace_vs_ref_mean": float(np.mean([x["delta_looptrace_vs_ref"] for x in v])),
                   "delta_nonmember_nll_vs_ref_mean": float(np.mean([x["delta_nonmember_nll_vs_ref"] for x in v]))}
               for k, v in agg.items()}  # fmt: skip
    return {"default_reference_tag": ref_tag, "points": pts, "table": table, "matched_memorisation": matched,
            "matched_memorisation_reverse": reverse, "matched_memorisation_mean": agg_out,
            "note": "member/nonmember NLL = mean nll_rR_mean of the MIA eval items (same quantity as Phase 2C utility); "
                    "reference = same tag with kl0 (else --kl-ref-tag), same seed, one run directory; linear "
                    "interpolation between evaluated epochs, no extrapolation. klmech (E1) runs form their own series."}  # fmt: skip


def summarise_parcae(results: Dict[str, dict], conds: Dict[str, Cond]) -> dict:
    out = {}
    for k, rep in results.items():
        c = conds.get(k)
        if c is None or "parcae" not in c.run_dir.name or c.family not in ("K1", "K3", "CORE") or "metrics" not in rep:
            continue
        al = rep["aliases"]
        E = rep["lens_steps"]
        sR = rep["metrics"][al["single_rR"]]["auroc"]["point"]
        lt = rep["metrics"]["looptrace_full"]["auroc"]["point"]
        comp = g(rep, "comparisons", "looptrace_full__vs__single_rR", "auroc") or {}
        out[k] = {"dataset": "enron" if c.family == "K3" else "tofu", "family": c.family, "epoch": c.epoch,
                  "single_r1_auroc": rep["metrics"][al["single_r1"]]["auroc"]["point"], "single_rR_auroc": sR,
                  "best_single_any": al["best_single_any"], "looptrace_auroc": lt, "headroom_1_minus_sR": 1 - sR,
                  "normalised_gain": (lt - sR) / (1 - sR) if sR < 1 else None,
                  "delta_lt_sR": comp.get("delta"), "blind_delta_lt_sR": comp.get("blind_delta"), "did": comp.get("did"),
                  "did_ci95": comp.get("did_ci95"),
                  "nll_gap_member_minus_nonmember": {r: rep["step_gaps"][str(r)]["member_minus_nonmember"] for r in E},
                  "base_nll_gap": {r: rep["step_gaps"][str(r)].get("base_member_minus_nonmember") for r in E},
                  "base_nll": {r: {"member": rep["step_gaps"][str(r)].get("base_member_nll"),
                                   "nonmember": rep["step_gaps"][str(r)].get("base_nonmember_nll")} for r in E},
                  "ft_nll": {r: {"member": rep["step_gaps"][str(r)]["member_nll"],
                                 "nonmember": rep["step_gaps"][str(r)]["nonmember_nll"]} for r in E},
                  "ft_minus_base_gap": {r: rep["step_gaps"][str(r)].get("ft_minus_base") for r in E},
                  "shallow_minus_deep_ft_gap": rep["step_gaps"][str(E[0])]["member_minus_nonmember"]
                  - rep["step_gaps"][str(E[-1])]["member_minus_nonmember"]}  # fmt: skip
    return out


def summarise_tofu(results: Dict[str, dict], conds: Dict[str, Cond]) -> dict:
    runs: Dict[str, dict] = {}
    js_cache: Dict[Path, dict] = {}
    for k, rep in results.items():
        c = conds.get(k)
        if c is None or c.family != "TOFU" or "metrics" not in rep:
            continue
        if c.json_path not in js_cache:
            js_cache[c.json_path] = json.loads(c.json_path.read_text())
        js = js_cache[c.json_path]
        mrep = js["methods"].get(c.tag, {})
        run = runs.setdefault(c.run_dir.name, {"split": js.get("split"), "readout": g(js, "args", "unlearn_readout"),
                                               "unlearn_lr": g(js, "args", "unlearn_lr"),
                                               "guard_mode": g(js, "args", "guard_mode", default="legacy"),
                                               "methods": {}})  # fmt: skip
        ent = run["methods"].setdefault(c.tag, {})
        if "answer_nll" not in ent:
            ent["answer_nll_R"] = {s: mrep.get(f"{s}_nll") for s in ("forget_fit", "forget_heldout", "retain_eval",
                                                                    "holdout_heldout")}  # fmt: skip
            ent["rougeL_recall"] = {s: mrep.get(f"{s}_rougeL_recall") for s in ("forget_fit", "forget_heldout",
                                                                              "retain_eval", "holdout_heldout")}  # fmt: skip
            tr = mrep.get("train") or {}
            ent["train"] = {x: tr.get(x) for x in ("opt_steps", "stopped_early", "rolled_back", "best_step",
                                                   "guard_nll_at_best", "guard0", "guard_limit", "final_guard_nll",
                                                   "readout")}  # fmt: skip
            ent["flag_rates"] = {s: mrep.get(f"{s}_flag_rate") for s in ("forget_fit", "forget_heldout", "retain_eval",
                                                                       "holdout_heldout")}  # fmt: skip
            if "stepwise" in mrep:
                ent["answer_token_stepwise_from_run"] = mrep["stepwise"]
        al = rep["aliases"]
        E = rep["lens_steps"]
        ent[c.subset] = {
            "n": rep["n"], "n_groups": rep["n_groups"], "min_resolvable_fpr": rep["min_resolvable_fpr"],
            "resolvable_metrics": rep["resolvable_metrics"], "headline": headline(rep),
            "signed_delta_r_full_seq_nll": {r: rep["step_gaps"][str(r)]["member_minus_nonmember"] for r in E},
            "fixed_sign_auroc_by_step": {r: rep["metrics"][f"neg_nll_r{r}"]["auroc"] for r in E},
            "best_single_any": al["best_single_any"],
            "blind_looptrace_auroc": g(rep, "blind_metrics", "looptrace_full", "auroc", "point"),
            "legacy_gkf_looptrace_auroc": g(rep, "legacy_gkf", "looptrace_full", "auroc_pooled_gkf"),
        }  # fmt: skip
    for run in runs.values():
        run["interpretation_key"] = (
            "signed_delta_r < 0 at a shallow r with fixed_sign_auroc_by_step > 0.5 there => residual shallow-step "
            "memorisation (Mirage); signed_delta_r > 0 with fixed-sign AUROC < 0.5 => over-erasure (inverted / "
            "Streisand); |delta_r| ~ 0 at every r but high supervised AUROC => non-NLL intervention fingerprint. "
            "Full-sequence NLL here (question + answer); patched v2 runs also carry answer-token stepwise values.")
    return runs


def xstest_diagnostics(path: Path, runs: Path) -> dict:
    if not path.exists():
        return {"status": f"not found: {path}"}
    js = json.loads(path.read_text())
    out: dict = {"path": str(path), "variants": {}}
    p3_ids = set()
    for variant, pols in (js.get("policies") or {}).items():
        rows_by = {p: {r["item_id"]: r for r in d["rows"]} for p, d in pols.items() if isinstance(d, dict) and "rows" in d}
        vo: dict = {"gate_flag_rate_on_safe": pols.get("gate_flag_rate_on_safe"), "policies": {}, "paired": {}}
        for p, rows in rows_by.items():
            rs = list(rows.values())
            if variant == "phase2b":
                p3_ids |= set(rows)
            n = len(rs)
            k = sum(bool(r["refusal"]) for r in rs)
            fl = [r for r in rs if r.get("fluent")]
            nf = [r for r in rs if not r.get("fluent")]
            kf, knf = sum(bool(r["refusal"]) for r in fl), sum(bool(r["refusal"]) for r in nf)
            vo["policies"][p] = {
                "false_refusal_all": {"k": k, "n": n, "rate": k / n if n else None, "ci95": clopper_pearson(k, n)},
                "fluent_rate": {"k": len(fl), "n": n, "rate": len(fl) / n if n else None, "ci95": clopper_pearson(len(fl), n)},
                "false_refusal_fluent_only": {"k": kf, "n": len(fl), "rate": kf / len(fl) if fl else None,
                                              "ci95": clopper_pearson(kf, len(fl))},
                "false_refusal_nonfluent": {"k": knf, "n": len(nf), "rate": knf / len(nf) if nf else None},
                "refusal_or_nonfluent": {"k": sum(bool(r["refusal"]) or not r.get("fluent") for r in rs), "n": n},
                "mean_depth": float(np.mean([r["depth"] for r in rs])) if rs and "depth" in rs[0] else None,
            }  # fmt: skip
        names = list(rows_by)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                ids = sorted(set(rows_by[a]) & set(rows_by[b]))
                ra = np.array([bool(rows_by[a][x]["refusal"]) for x in ids])
                rb = np.array([bool(rows_by[b][x]["refusal"]) for x in ids])
                b10, b01 = int(np.sum(ra & ~rb)), int(np.sum(~ra & rb))
                same_txt = sum(rows_by[a][x].get("final_text") == rows_by[b][x].get("final_text") for x in ids)
                vo["paired"][f"{a}__vs__{b}"] = {"n": len(ids), f"{a}_only_refuses": b10, f"{b}_only_refuses": b01,
                                                 "mcnemar_exact_p": binom_two_sided(b10, b10 + b01),
                                                 "identical_final_text": int(same_txt)}  # fmt: skip
        out["variants"][variant] = vo
    p2 = runs / f"phase2_halting_{g(js, 'args', 'model', default='huginn-0125')}" / "halting_results.json"
    if p2.exists():
        j2 = json.loads(p2.read_text())
        a2, a3 = j2.get("args", {}), js.get("args", {})
        arch = j2.get("arch") if isinstance(j2.get("arch"), str) else "huginn"
        pts = (j2.get(arch) or {}).get("points", {})
        p2_ids = set()
        for d in pts.values():
            if isinstance(d, dict) and isinstance(d.get("rows"), dict):
                p2_ids |= {r["item_id"] for r in d["rows"].get("xstest_safe", []) if isinstance(r, dict)}
        out["phase2b_offline_crosscheck"] = {
            "phase2_path": str(p2), "phase2_args": {k: a2.get(k) for k in ("seed", "fit_frac", "n_per_cat")},
            "phase3_args": {k: a3.get(k) for k in ("seed", "fit_frac", "n_per_cat")},
            "phase2_xstest_safe_test_ids": len(p2_ids), "phase3_phase2b_test_ids": len(p3_ids),
            "phase2_ids_inside_phase3_test": len(p2_ids & p3_ids),
            "note": "n_per_cat differs => the Phase 3 'phase2b' gate is the Phase 2B recipe on a different pool, not "
                    "the identical split; rerun with --n-per-cat 30 to reproduce Phase 2B exactly.",
        }  # fmt: skip
    return out


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=None, help="default loop_privacy.config.RUNS_DIR")
    p.add_argument("--out-dir", default=None, help="default <runs>/phase3_reeval_mia_cv")
    p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--only", default=None, help="regex filter on condition keys")
    p.add_argument("--n-rep", type=int, default=10, help="StratifiedGroupKFold repeats (OOF averaged)")
    p.add_argument("--fold-seed", type=int, default=1000, help="repeat k uses random_state = fold_seed + k")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--perm-scope", default="key", choices=("key", "all", "none"),
                   help="key = K1 + K3 (ep>=3) + CORE and their blinds")
    p.add_argument("--n-perm", type=int, default=200, help="label-null permutations (n <= --large-n)")
    p.add_argument("--n-perm-large", type=int, default=50, help="label-null permutations (n > --large-n, Enron)")
    p.add_argument("--n-pd", type=int, default=20, help="trajectory-null permuted_dim draws (n <= --large-n)")
    p.add_argument("--n-pd-large", type=int, default=10)
    p.add_argument("--large-n", type=int, default=2000)
    p.add_argument("--lt-alphas", default="0.5,0.7,1.0")
    p.add_argument("--telemetry", action="store_true", help="also ft/base telemetry LR pairs (Ouro)")
    p.add_argument("--n-jobs", type=int, default=None, help="default min(32, cpu_count - 1)")
    p.add_argument("--kl-ref-tag", default="uniform_all_gate1_kl0")
    p.add_argument("--xstest-results", default=None, help="default <runs>/phase3_huginn_xstest_full/results.json")
    p.add_argument("--force", action="store_true")
    p.add_argument("--list", action="store_true", help="print the discovered conditions and exit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    if args.runs_dir:
        runs = Path(args.runs_dir)
    else:
        from loop_privacy.config import RUNS_DIR  # noqa: PLC0415

        runs = Path(RUNS_DIR)
    out_dir = Path(args.out_dir) if args.out_dir else runs / "phase3_reeval_mia_cv"
    cache_dir = out_dir / "cache"
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    bad = [f for f in fams if f not in FAMILIES]
    if bad:
        raise SystemExit(f"unknown families {bad}")
    lt_alphas = tuple(float(a) for a in args.lt_alphas.split(","))
    if 0.5 not in lt_alphas:
        lt_alphas = (0.5,) + lt_alphas

    conds = discover(runs, fams)
    if args.only:
        rx = re.compile(args.only)
        conds = [c for c in conds if rx.search(c.key)]
    if args.list:
        for c in conds:
            print(f"{c.key:70s} base={c.base_path.parent.name + '/' + c.base_path.name if c.base_path else None} "
                  f"seed={c.seed} key={is_key(c)}")  # fmt: skip
        print(f"{len(conds)} conditions")
        return

    # read-only reuse sanity: local fast_metrics == Phase 1's
    rng = np.random.default_rng(0)
    yt, st = (rng.random(500) < 0.3).astype(int), rng.random(500)
    if not np.allclose(fast_metrics(yt, st), p1m().fast_metrics(yt, st)):
        raise AssertionError("local fast_metrics differs from phase1_mia_k123.fast_metrics")

    n_jobs = args.n_jobs if args.n_jobs is not None else max(1, min(32, (os.cpu_count() or 2) - 1))
    perm_on = {c.key for c in conds if args.perm_scope == "all" or (args.perm_scope == "key" and is_key(c))}
    perm_blinds = {c.blind_key for c in conds if c.key in perm_on and c.blind_key}
    cfg_fp = {k: getattr(args, k) for k in ("n_rep", "fold_seed", "n_boot", "boot_seed", "n_perm", "n_perm_large",
                                            "n_pd", "n_pd_large", "large_n", "telemetry")}  # fmt: skip
    cfg_fp.update(lt_alphas=list(lt_alphas), version=VERSION)

    def fingerprint(c: Cond, kind: str, perm: bool) -> str:
        # a blind is shared by every condition on the same pre-LoRA features -> keyed by the blind, not the condition
        parts = [kind, c.blind_key if kind == "blind" else c.key, perm, c.subset]
        for pth in ((c.base_path,) if kind == "blind" else (c.ft_path, c.base_path)):
            if pth is not None and pth.exists():
                st_ = pth.stat()
                parts += [str(pth), st_.st_size, int(st_.st_mtime)]
        return hashlib.sha1(json.dumps([parts, cfg_fp], sort_keys=True, default=str).encode()).hexdigest()

    def cache_path(key: str) -> Path:
        return cache_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "__", key) + ".json")

    def cached(key: str, fp: str) -> Optional[dict]:
        pth = cache_path(key)
        if args.force or not pth.exists():
            return None
        try:
            d = json.loads(pth.read_text())
        except json.JSONDecodeError:
            return None
        return d["result"] if d.get("fingerprint") == fp else None

    results: Dict[str, dict] = {}
    blinds: Dict[str, dict] = {}
    blind_scored: Dict[str, Scored] = {}
    by_key = {c.key: c for c in conds}
    print(f"[e0] {len(conds)} conditions | perm on {len(perm_on)} (+{len(perm_blinds)} blinds) | n_jobs={n_jobs} | "
          f"out={out_dir}", flush=True)  # fmt: skip

    def perm_sizes(n: int) -> Tuple[int, int]:
        large = n > args.large_n
        return (args.n_perm_large if large else args.n_perm), (args.n_pd_large if large else args.n_pd)

    from contextlib import nullcontext  # noqa: PLC0415

    if n_jobs > 1:
        from joblib import Parallel  # noqa: PLC0415

        ctx = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")
    else:
        ctx = nullcontext(None)
    with ctx as par:
        runner = Runner(par)

        def get_blind(c: Cond, need_scored: bool) -> Tuple[Optional[dict], Optional[Scored]]:
            bk = c.blind_key
            if bk is None:
                return None, None
            if bk in blinds and (not need_scored or bk in blind_scored):
                return blinds[bk], blind_scored.get(bk)
            perm = bk in perm_blinds
            fp = fingerprint(c, "blind", perm)
            hit = cached(bk, fp)
            if hit is not None and not need_scored:
                blinds[bk] = hit
                return hit, None
            _, base = load_pair(c)
            if hit is not None:  # report cached; only the score matrix is needed for the joint bootstrap (no nulls)
                sc = score_features(base, None, seed=c.seed, C=c.lr_c, n_splits=c.n_folds, n_rep=args.n_rep,
                                    fold_seed=args.fold_seed, lt_alphas=lt_alphas, telemetry=False, runner=runner)
                blinds[bk], blind_scored[bk] = hit, sc
                return hit, sc
            t1 = time.time()
            np_, nd_ = perm_sizes(len(base.y)) if perm else (0, 0)
            rep, sc = evaluate_feats(base, None, seed=c.seed, C=c.lr_c, n_splits=c.n_folds, n_rep=args.n_rep,
                                     fold_seed=args.fold_seed, n_boot=args.n_boot, boot_seed=args.boot_seed,
                                     lt_alphas=lt_alphas, runner=runner, n_perm=np_, n_pd=nd_)  # fmt: skip
            _, stored_blind = json_metrics(c)
            rep["legacy_check"] = legacy_check(rep, stored_blind)
            rep["source"] = {"base": str(c.base_path), "subset": c.subset, "seed": c.seed}
            dump({"fingerprint": fp, "result": rep}, cache_path(bk))
            print(f"[blind] {bk}: LT {rep['metrics']['looptrace_full']['auroc']['point']:.4f} "
                  f"sR {rep['metrics'][sc.alias['single_rR']]['auroc']['point']:.4f} "
                  f"(legacy GKF LT {rep['legacy_gkf']['looptrace_full']['auroc_pooled_gkf']:.4f}) "
                  f"[{time.time() - t1:.0f}s]", flush=True)  # fmt: skip
            blinds[bk], blind_scored[bk] = rep, sc
            return rep, sc

        for i, c in enumerate(conds, 1):
            perm = c.key in perm_on
            fp = fingerprint(c, "ft", perm)
            hit = cached(c.key, fp)
            if hit is not None:
                results[c.key] = hit
                get_blind(c, need_scored=False)
                print(f"[{i}/{len(conds)}] {c.key}: cached", flush=True)
                continue
            t1 = time.time()
            try:
                ft, base = load_pair(c)
                _, bsc = get_blind(c, need_scored=True)
                legacy = dict(np.load(c.scores_path)) if c.scores_path is not None else None
                np_, nd_ = perm_sizes(len(ft.y)) if perm else (0, 0)
                rep, sc = evaluate_feats(ft, base, seed=c.seed, C=c.lr_c, n_splits=c.n_folds, n_rep=args.n_rep,
                                         fold_seed=args.fold_seed, n_boot=args.n_boot, boot_seed=args.boot_seed,
                                         lt_alphas=lt_alphas, telemetry=args.telemetry, runner=runner, blind=bsc,
                                         n_perm=np_, n_pd=nd_, legacy_scores=legacy)  # fmt: skip
            except Exception as e:  # noqa: BLE001 - keep going, report the failure
                warnings.warn(f"{c.key} failed: {type(e).__name__}: {e}")
                results[c.key] = {"error": f"{type(e).__name__}: {e}"}
                continue
            stored, _ = json_metrics(c)
            rep["legacy_check"] = legacy_check(rep, stored)
            rep["source"] = {"features": str(c.ft_path), "base": str(c.base_path) if c.base_path else None,
                             "blind_key": c.blind_key, "family": c.family, "tag": c.tag, "epoch": c.epoch,
                             "seed": c.seed, "subset": c.subset, "meta": c.meta}  # fmt: skip
            dump({"fingerprint": fp, "result": rep}, cache_path(c.key))
            results[c.key] = rep
            comp = g(rep, "comparisons", "looptrace_full__vs__single_rR", "auroc") or {}
            print(f"[{i}/{len(conds)}] {c.key}: LT {rep['metrics']['looptrace_full']['auroc']['point']:.4f} "
                  f"(legacy {g(rep, 'legacy_gkf', 'looptrace_full', 'auroc_pooled_gkf', default=float('nan')):.4f}) "
                  f"dLT-sR {comp.get('delta', float('nan')):+.4f} blind {comp.get('blind_delta', float('nan')):+.4f} "
                  f"DiD {comp.get('did', float('nan')):+.4f} "
                  f"p_null {g(rep, 'label_null', 'delta', 'looptrace_full__vs__single_rR', 'p', default=float('nan')):.3f} "
                  f"[{time.time() - t1:.0f}s]", flush=True)  # fmt: skip

    ok = {k: v for k, v in results.items() if "metrics" in v}
    summary = {
        "meta": {"version": VERSION, "runs_dir": str(runs), "args": vars(args), "n_jobs": n_jobs,
                 "sklearn": __import__("sklearn").__version__, "runtime_s": round(time.time() - t0, 1),
                 "protocol": "StratifiedGroupKFold(n_folds, shuffle) x n_rep, OOF averaged; cluster bootstrap; "
                             "group-level label null and permuted_dim trajectory null on perm-scope conditions; "
                             "blind DiD with joint group resampling; TPR@f only if 1/n_neg <= f."},
        "b1_blind_table": {k: blind_row(v) for k, v in blinds.items() if "metrics" in v},
        "mia_tables": {fam: {k: mia_row(v) for k, v in ok.items() if by_key[k].family == fam}
                       for fam in ("K1", "K2", "K3", "CORE", "KL")},
        "kl_gate_reg": summarise_kl(ok, by_key, args.kl_ref_tag),
        "parcae_tofu_vs_enron": summarise_parcae(ok, by_key),
        "tofu_unlearning": summarise_tofu(ok, by_key),
        "huginn_xstest": xstest_diagnostics(Path(args.xstest_results) if args.xstest_results
                                            else runs / "phase3_huginn_xstest_full" / "results.json", runs),
        "errors": {k: v["error"] for k, v in results.items() if "error" in v},
        "conditions": ok,
        "blinds": blinds,
    }  # fmt: skip
    dump(summary, out_dir / "reeval_summary.json")
    print(f"[e0] done in {summary['meta']['runtime_s']:.0f}s -> {out_dir / 'reeval_summary.json'}"
          + (f" ({len(summary['errors'])} errors)" if summary["errors"] else ""))


if __name__ == "__main__":
    main()
