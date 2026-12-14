#!/usr/bin/env python3
"""Feature-block ablation + step-wise zero-label scores (CPU only) for every LoopTrace-MIA condition.

Reads the cached ``features_ft_*_ep*.npz`` / ``features_base_*.npz`` of the Phase 1/2/3 runs (``phase1_k1_*``,
``phase1_k2_*``, ``phase1_k3_*``, ``phase3_k3_*``, ``phase2_*_core_only_*``) and of every Phase 4 run
(``phase4_k1_*``, ``phase4_k3_enron10k_*``, ``phase4_core_*``, ``phase4_ff_*``, ``phase4_hdepth_*``). Nothing is
re-extracted. Phase 0/1/2/3 code is imported read-only (``phase3_reeval_mia_cv`` -> ``phase1_mia_k123``).

Protocol (identical to E0 = phase3_reeval_mia_cv e0-v1, settings read from its reeval_summary.json)
  StratifiedGroupKFold(n_folds, shuffle) x n_rep (fold seed 1000 + k), StandardScaler + LogisticRegression(C, lbfgs),
  per-row OOF probability averaged over repeats -> one AUROC; author / sender cluster bootstrap (2000 draws, the same
  draws for every score and for the blind) -> paired deltas and blind DiD = Delta_FT - Delta_blind (the blind is the
  identical pipeline on the pre-LoRA features of the same items); TPR@f only if 1/n_neg <= f.
  Reproduction gate: for every condition present in reeval_summary.json, looptrace_full and best_single_any AUROC (FT
  and blind) must equal E0 within --tol (default 1e-6), otherwise the script aborts.

Supervised feature subsets (column regexes on the Phase 1 feature names; every column is assigned to exactly one of
three provenance classes -- logit / hidden / exit -- and an unclassified column aborts the run):
  logit  : nll_*, nll_tail_*, ent_*, ent_tail_*, mink*_r*, minkpp*_r*, dnll_*, dent_*, tot_dnll*, tot_dent*
  hidden : hnorm_*, reld_*, cos_*, lat_exit_* (lat_exit is a deterministic function of the hidden-state rel_d)
  exit   : exp_exit*, gate_ent*, pdf_*, tau* (Ouro native exit gate)
  1 best_single_any   post-hoc argmax over single_r{r} (r = every lens step), as in E0
  2 endpoints_only    single_r1 + single_rR (no dynamics / exit)
  3 all_steps_singles single-step blocks of every lens step (no step-to-step deltas / cosines / exit)
  4 logit_nll_only    GRAY-BOX: every logit-derived column (all steps + their step-to-step deltas); no hidden-state
                      norm / update norm / cosine, no exit telemetry
  5 dyn_only          step-to-step dynamics block of Phase 1 (reld, cos, dnll, dent, tot_*), no single-step columns
  6 hidden_only       hidden-state norms + update norms + cosines (+ lat_exit)
  7 exit_only         Ouro exit telemetry only (skipped for models without a native exit gate)
  8 looptrace_full    Phase 1 LoopTrace-Full (= E0 looptrace_full, asserted)
  + looptrace_logit   looptrace_full restricted to logit columns (gray-box LoopTrace)
  + looptrace_no_exit looptrace_full without the Ouro exit telemetry (Ouro only)
Zero-label scores (no member labels, no CV): neg_nll_r{r}, minkpp{10,20}_r{r}, neg_mink20_r{r} at every lens step,
  bb_loss / bb_minkpp20 (= step R), lt_scalar_a{a} = -(NLL_R - a NLL_1) and mkpp_contrast_a{a} = MinK++_R - a MinK++_1
  for a in --alphas, oracle_ref (FT only; needs the pre-LoRA model). best_zero_label_step = post-hoc argmax of
  minkpp20_r{r} (flagged as post hoc). Every zero-label comparison also gets the blind DiD.

Output: <out-dir>/ablation_summary.json (+ per-condition cache in <out-dir>/cache; --force recomputes).

Usage:
  python scripts/phase4_feature_ablation.py --list
  python scripts/phase4_feature_ablation.py --n-jobs 30
  python scripts/phase4_feature_ablation.py --runs-glob 'phase4_k3_*,phase3_k3_*' --n-jobs 30
  python scripts/phase4_feature_ablation.py --only '^K1/' --scope all
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import time
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import phase3_reeval_mia_cv as rv  # noqa: E402  (read-only reuse: CV, bootstrap, discovery, E0 constants)

VERSION = "p4-ablation-v1"
FAMILIES = ("K1", "K2", "K3", "CORE")
# Phase 4 run directories -> E0 families (prepended to rv.FAMILY_PATTERNS in-process only; E0 itself is unchanged).
PHASE4_FAMILY_PATTERNS = (
    ("CORE", r"^phase4_core_"),
    ("K1", r"^phase4_(k1|ff_k1|hdepth_k1|fft_k1)_"),
    ("K3", r"^phase4_(k3_enron|ff_k3|hdepth_k3|fft_k3|echr_)"),  # Enron-10k incl. DP-SGD; ECHR = 2nd real-world set
)  # fmt: skip
PROVENANCE_RX = {
    "logit": r"^(nll_|nll_tail_|ent_|ent_tail_|mink\d+_|minkpp\d+_|dnll_|dent_|tot_dnll|tot_dent)",
    "hidden": r"^(hnorm_|reld_|cos_|lat_exit_)",
    "exit": r"^(exp_exit|gate_ent|pdf_|tau\d)",
}
SUPERVISED_ORDER = ("endpoints_only", "all_steps_singles", "logit_nll_only", "dyn_only", "hidden_only", "exit_only",
                    "looptrace_logit", "looptrace_no_exit", "looptrace_full")  # fmt: skip
E0_SUMMARY_DEFAULT = "phase3_reeval_mia_cv/reeval_summary.json"


# ============================================================================================ discovery


@contextmanager
def phase4_discovery():
    """Let rv.discover classify phase4_* run directories (in-process override, restored on exit)."""
    old = rv.FAMILY_PATTERNS
    rv.FAMILY_PATTERNS = tuple(PHASE4_FAMILY_PATTERNS) + tuple(old)
    try:
        yield
    finally:
        rv.FAMILY_PATTERNS = old


def discover_conditions(runs: Path, families: Sequence[str]) -> List["rv.Cond"]:
    with phase4_discovery():
        return rv.discover(runs, families)


# ============================================================================================ feature subsets


def provenance(names: Sequence[str]) -> Dict[int, str]:
    kind, bad = {}, []
    for i, n in enumerate(names):
        hits = [k for k, rx in PROVENANCE_RX.items() if re.match(rx, n)]
        if len(hits) != 1:
            bad.append((n, hits))
        else:
            kind[i] = hits[0]
    if bad:
        raise AssertionError(f"columns without a unique provenance class (logit / hidden / exit): {bad[:8]}")
    return kind


def build_blocks(names: Sequence[str], E: List[int]) -> Tuple[Dict[str, List[int]], Dict[int, List[int]]]:
    """Column index lists of every supervised subset (sorted, E0 order for the Phase 1 families)."""
    names = list(names)
    cols = rv.p1m().family_columns(names, E)
    singles = {r: rv.single_cols(names, r) for r in E}
    if singles[E[0]] != cols["single_r1"] or singles[E[-1]] != cols["single_rR"]:
        raise AssertionError("single-step column reconstruction differs from phase1_mia_k123.family_columns")
    kind = provenance(names)
    logit = [i for i in range(len(names)) if kind[i] == "logit"]
    hidden = [i for i in range(len(names)) if kind[i] == "hidden"]
    exit_ = [i for i in range(len(names)) if kind[i] == "exit"]
    full = list(cols["full"])
    blocks = {
        "endpoints_only": sorted(set(cols["single_r1"]) | set(cols["single_rR"])),
        "all_steps_singles": sorted(set().union(*map(set, singles.values()))),
        "logit_nll_only": logit,
        "dyn_only": sorted(cols["dyn"]),
        "hidden_only": hidden,
        "exit_only": exit_,
        "looptrace_logit": sorted(set(full) & set(logit)),
        "looptrace_no_exit": sorted(set(full) - set(exit_)),
        "looptrace_full": full,
    }
    if not exit_:  # no native exit gate (Huginn / Parcae / BeNice / dense): exit_only undefined, no_exit == full
        blocks.pop("exit_only")
        blocks.pop("looptrace_no_exit")
    for k, v in blocks.items():
        if not v:
            raise AssertionError(f"empty feature subset {k}")
    leak = [names[i] for i in blocks["logit_nll_only"] + blocks["looptrace_logit"] if kind[i] != "logit"]
    if leak:
        raise AssertionError(f"non-logit columns in a gray-box subset: {leak[:5]}")
    return blocks, singles


def zero_label_scores(F, base, E: List[int], alphas: Sequence[float]) -> Dict[str, np.ndarray]:
    col = {n: i for i, n in enumerate(F.names)}
    c = lambda n: F.X[:, col[n]].astype(np.float64)  # noqa: E731
    r1, R = E[0], E[-1]
    out: Dict[str, np.ndarray] = {}
    for r in E:
        out[f"neg_nll_r{r}"] = -c(f"nll_r{r}_mean")
        out[f"minkpp20_r{r}"] = c(f"minkpp20_r{r}")
        out[f"minkpp10_r{r}"] = c(f"minkpp10_r{r}")
        out[f"neg_mink20_r{r}"] = -c(f"mink20_r{r}")
    out["bb_loss"] = out[f"neg_nll_r{R}"]
    out["bb_minkpp20"] = out[f"minkpp20_r{R}"]
    for a in alphas:
        out[f"lt_scalar_a{a:g}"] = -(c(f"nll_r{R}_mean") - a * c(f"nll_r{r1}_mean"))
        out[f"mkpp_contrast_a{a:g}"] = c(f"minkpp20_r{R}") - a * c(f"minkpp20_r{r1}")
    if base is not None:
        out["oracle_ref"] = -(c(f"nll_r{R}_mean") - base.X[:, col[f"nll_r{R}_mean"]].astype(np.float64))
    return out


# ============================================================================================ scoring


class Scores:
    """Score matrix of one feature file (FT or blind): repeat-averaged SGKF OOF (supervised) + raw zero-label scores."""

    def __init__(self, names: List[str], S: np.ndarray, kinds: Dict[str, str], n_features: Dict[str, int],
                 rep_auc: Dict[str, List[float]]):  # fmt: skip
        self.names, self.S, self.kinds, self.n_features, self.rep_auc = names, S, kinds, n_features, rep_auc

    def row(self, name: str) -> np.ndarray:
        return self.S[self.names.index(name)]


def score_file(F, base, *, seed: int, C: float, n_splits: int, n_rep: int, fold_seed: int, alphas: Sequence[float],
               runner: "rv.Runner") -> Scores:  # fmt: skip
    """Same estimator / folds / repeat averaging as rv.score_features, for the Phase 4 subsets."""
    E = rv.lens_steps(F.names)
    if base is not None and (list(base.names) != list(F.names) or not np.array_equal(base.item_ids, F.item_ids)):
        raise ValueError("base / FT features are not aligned")
    X, y, g = F.X.astype(np.float64), F.y.astype(int), F.groups
    blocks, singles = build_blocks(F.names, E)
    lr_sets = {f"single_r{r}": X[:, singles[r]] for r in E}
    lr_sets.update({k: X[:, v] for k, v in blocks.items()})
    tasks, keys = [], []
    for name, Z in lr_sets.items():
        for k in range(n_rep):
            tasks.append((Z, y, g, "sgkf", n_splits, fold_seed + k, C, seed))
            keys.append((name, k))
    outs = dict(zip(keys, runner.cv(tasks)))
    names, rows, kinds, rep_auc = [], [], {}, {}
    for name in lr_sets:
        oofs = np.stack([outs[(name, k)][0] for k in range(n_rep)])
        names.append(name)
        rows.append(oofs.mean(0))
        kinds[name] = "supervised"
        rep_auc[name] = [rv.auroc(y, o) for o in oofs]
    for name, s in zero_label_scores(F, base, E, alphas).items():
        names.append(name)
        rows.append(s)
        kinds[name] = "zero_label"
    return Scores(names, np.stack(rows), kinds, {n: int(Z.shape[1]) for n, Z in lr_sets.items()}, rep_auc)


def resolve_aliases(sc: Scores, y: np.ndarray, E: List[int]) -> Dict[str, str]:
    pt = lambda n: rv.auroc(y, sc.row(n))  # noqa: E731
    single = [f"single_r{r}" for r in E]
    mk = [f"minkpp20_r{r}" for r in E]
    return {"best_single_any": max(single, key=pt), "best_single_endpoint": max(single[:1] + single[-1:], key=pt),
            "best_zero_label_step": max(mk, key=pt)}  # fmt: skip


def comparison_list(sc: Scores, E: List[int], alphas: Sequence[float]) -> List[Tuple[str, str]]:
    R = E[-1]
    comps = [("looptrace_full", "best_single_any")]
    blocks = [b for b in SUPERVISED_ORDER if b in sc.names]
    for b in blocks:
        if b != "looptrace_full":
            comps += [(b, "best_single_any"), (b, "looptrace_full")]
    for a, b in (("logit_nll_only", "endpoints_only"), ("all_steps_singles", "endpoints_only"),
                 ("looptrace_logit", "endpoints_only"), ("dyn_only", "endpoints_only")):
        if a in sc.names and b in sc.names:
            comps.append((a, b))
    if "single_r8" in sc.names and "single_r16" in sc.names:
        comps.append(("single_r8", "single_r16"))
    pairs = [(r, R) for r in E[:-1]]
    if 8 in E and 16 in E and R != 16:
        pairs.append((8, 16))
    for ra, rb in pairs:
        comps += [(f"minkpp20_r{ra}", f"minkpp20_r{rb}"), (f"neg_nll_r{ra}", f"neg_nll_r{rb}")]
    for a in alphas:
        comps += [(f"mkpp_contrast_a{a:g}", "bb_minkpp20"), (f"lt_scalar_a{a:g}", "bb_minkpp20"),
                  (f"lt_scalar_a{a:g}", "bb_loss")]  # fmt: skip
    comps += [("best_zero_label_step", "bb_minkpp20"), ("bb_minkpp20", "bb_loss")]
    return comps


def report(sc: Scores, blind: Optional[Scores], y: np.ndarray, groups: np.ndarray, aliases: Dict[str, str],
           comps: Sequence[Tuple[str, str]], *, n_boot: int, boot_seed: int, runner: "rv.Runner") -> dict:  # fmt: skip
    """E0 rv.report semantics (same group order, draws, validity filter) for an arbitrary comparison list."""
    y = y.astype(int)
    names, S = list(sc.names), sc.S
    if blind is not None:
        names += [f"blind:{n}" for n in blind.names]
        S = np.vstack([S, blind.S])
    members = rv.group_members(groups)
    draws = np.random.default_rng(boot_seed).integers(0, len(members), size=(n_boot, len(members)))
    boot = runner.boot(y, S, members, draws)
    n_neg = int(len(y) - y.sum())
    res = rv.resolvable(n_neg)
    kidx = [rv.METRICS.index(m) for m in res]
    point = np.stack([rv.fast_metrics(y, s) for s in S])
    nf = len(sc.names)
    out: dict = {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": n_neg, "n_groups": len(members), "n_boot_valid": len(boot),
        "resolvable_metrics": res, "aliases": aliases, "n_features": sc.n_features,
        "cv_repeat_auroc": {n: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                            for n, v in sc.rep_auc.items()},
        "metrics": {n: {"kind": sc.kinds[n], **{rv.METRICS[k]: {"point": float(point[i, k]), "ci95": rv._ci(boot[:, i, k])}
                                                for k in kidx}} for i, n in enumerate(sc.names)},
        "comparisons": {},
    }  # fmt: skip
    if blind is not None:
        out["blind_metrics"] = {n: {rv.METRICS[k]: {"point": float(point[nf + j, k]), "ci95": rv._ci(boot[:, nf + j, k])}
                                    for k in kidx} for j, n in enumerate(blind.names)}  # fmt: skip
    for a, b in comps:
        ra, rb = aliases.get(a, a), aliases.get(b, b)
        if ra not in sc.names or rb not in sc.names or ra == rb:
            continue
        ia, ib = sc.names.index(ra), sc.names.index(rb)
        ja = jb = None
        if blind is not None and ra in blind.names and rb in blind.names:
            ja, jb = nf + blind.names.index(ra), nf + blind.names.index(rb)
        ent = {"a": ra, "b": rb, "post_hoc": a.startswith("best_") or b.startswith("best_")}
        for k in kidx:
            d_pt, d_bt = point[ia, k] - point[ib, k], boot[:, ia, k] - boot[:, ib, k]
            e = {"delta": float(d_pt), "ci95": rv._ci(d_bt), "p_one_sided": float(np.mean(d_bt <= 0))}
            if ja is not None:
                b_pt, b_bt = point[ja, k] - point[jb, k], boot[:, ja, k] - boot[:, jb, k]
                e.update(blind_delta=float(b_pt), blind_delta_ci95=rv._ci(b_bt), did=float(d_pt - b_pt),
                         did_ci95=rv._ci(d_bt - b_bt), did_p_one_sided=float(np.mean((d_bt - b_bt) <= 0)))  # fmt: skip
            ent[rv.METRICS[k]] = e
        out["comparisons"][f"{a}__vs__{b}"] = ent
    return out


def verdict(c: Optional[dict]) -> Optional[str]:
    """Paper rule: robust = CI > 0 and DiD p < 0.05; partial = CI > 0 only; ns otherwise."""
    if not c or "auroc" not in c:
        return None
    a = c["auroc"]
    if a["ci95"][0] <= 0:
        return "ns"
    if "did_p_one_sided" in a and a["did_p_one_sided"] < 0.05:
        return "robust"
    return "partial"


# ============================================================================================ E0 reproduction gate


def e0_check(e0: Optional[dict], c: "rv.Cond", sc: Scores, blind: Optional[Scores], aliases: Dict[str, str],
             y: np.ndarray, tol: float) -> dict:  # fmt: skip
    if e0 is None:
        return {"status": "no_e0_summary"}
    row = rv.g(e0, "mia_tables", c.family, c.key)
    if row is None:
        return {"status": "not_in_e0"}
    out: dict = {"status": "checked", "tol": tol}
    lt = rv.auroc(y, sc.row("looptrace_full"))
    out["looptrace_full_abs_diff"] = abs(lt - row["looptrace_full:auroc"])
    out["best_single_any_same_step"] = aliases["best_single_any"] == row["best_single_any"]
    out["best_single_any_abs_diff"] = abs(rv.auroc(y, sc.row(aliases["best_single_any"])) - row["best_single_any:auroc"])
    brow = rv.g(e0, "b1_blind_table", c.blind_key) if c.blind_key else None
    if blind is not None and brow is not None and "looptrace_full:sgkf_auroc" in brow:
        out["blind_looptrace_full_abs_diff"] = abs(rv.auroc(y, blind.row("looptrace_full")) - brow["looptrace_full:sgkf_auroc"])
    bad = [k for k, v in out.items() if k.endswith("abs_diff") and v > tol]
    if not out["best_single_any_same_step"]:
        bad.append("best_single_any_same_step")
    out["ok"] = not bad
    out["failed"] = bad
    return out


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=None, help="default loop_privacy.config.RUNS_DIR")
    p.add_argument("--out-dir", default=None, help="default <runs>/phase4_feature_ablation")
    p.add_argument("--e0-summary", default=None, help=f"default <runs>/{E0_SUMMARY_DEFAULT}")
    p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--runs-glob", default=None, help="comma list of fnmatch patterns on run-directory names")
    p.add_argument("--only", default=None, help="regex filter on condition keys (e.g. '^K3/')")
    p.add_argument("--scope", default="all", choices=("all", "main"),
                   help="main = K2 + E0 key conditions (K1, CORE, K3 epoch >= 3)")
    p.add_argument("--alphas", default="0.25,0.5,1.0", help="depth-contrast weights a (NLL and Min-K%%++)")
    p.add_argument("--tol", type=float, default=1e-6, help="E0 reproduction tolerance (AUROC)")
    p.add_argument("--no-e0-assert", action="store_true", help="record E0 mismatches instead of aborting")
    p.add_argument("--n-jobs", type=int, default=None, help="default min(32, cpu_count - 1)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--list", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    if args.runs_dir:
        runs = Path(args.runs_dir)
    else:
        from loop_privacy.config import RUNS_DIR  # noqa: PLC0415

        runs = Path(RUNS_DIR)
    out_dir = Path(args.out_dir) if args.out_dir else runs / "phase4_feature_ablation"
    cache_dir = out_dir / "cache"
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    bad = [f for f in fams if f not in FAMILIES]
    if bad:
        raise SystemExit(f"unknown families {bad} (choose from {FAMILIES})")
    alphas = tuple(float(a) for a in args.alphas.split(","))

    e0_path = Path(args.e0_summary) if args.e0_summary else runs / E0_SUMMARY_DEFAULT
    e0 = json.loads(e0_path.read_text()) if e0_path.exists() else None
    if e0 is None:
        warnings.warn(f"{e0_path} not found: E0 reproduction gate disabled, default E0 settings used")
    a0 = rv.g(e0, "meta", "args", default={}) or {}
    n_rep, fold_seed = int(a0.get("n_rep", 10)), int(a0.get("fold_seed", 1000))
    n_boot, boot_seed = int(a0.get("n_boot", 2000)), int(a0.get("boot_seed", 0))

    conds = discover_conditions(runs, fams)
    if args.runs_glob:
        pats = [s.strip() for s in args.runs_glob.split(",") if s.strip()]
        conds = [c for c in conds if any(fnmatch.fnmatch(c.run_dir.name, p) for p in pats)]
    if args.only:
        rx = re.compile(args.only)
        conds = [c for c in conds if rx.search(c.key)]
    if args.scope == "main":
        conds = [c for c in conds if c.family == "K2" or rv.is_key(c)]
    if args.list:
        for c in conds:
            print(f"{c.key:75s} base={c.base_path.parent.name + '/' + c.base_path.name if c.base_path else None} "
                  f"seed={c.seed}")  # fmt: skip
        print(f"{len(conds)} conditions")
        return

    cfg_fp = {"version": VERSION, "n_rep": n_rep, "fold_seed": fold_seed, "n_boot": n_boot, "boot_seed": boot_seed,
              "alphas": list(alphas)}  # fmt: skip

    def stat(p: Optional[Path]) -> list:
        if p is None or not p.exists():
            return [None]
        s = p.stat()
        return [str(p), s.st_size, int(s.st_mtime)]

    def fingerprint(*parts) -> str:
        return hashlib.sha1(json.dumps([parts, cfg_fp], sort_keys=True, default=str).encode()).hexdigest()

    def cpath(key: str, ext: str) -> Path:
        return cache_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "__", key) + ext)

    n_jobs = args.n_jobs if args.n_jobs is not None else max(1, min(32, (os.cpu_count() or 2) - 1))
    print(f"[ablation] {len(conds)} conditions | n_rep={n_rep} fold_seed={fold_seed} n_boot={n_boot} | n_jobs={n_jobs} "
          f"| out={out_dir}", flush=True)  # fmt: skip
    results: Dict[str, dict] = {}
    blind_mem: Dict[str, Scores] = {}

    if n_jobs > 1:
        from joblib import Parallel  # noqa: PLC0415

        ctx = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")
    else:
        ctx = nullcontext(None)
    with ctx as par:
        runner = rv.Runner(par)

        def blind_scores(c: "rv.Cond", base) -> Optional[Scores]:
            if base is None or c.blind_key is None:
                return None
            if c.blind_key in blind_mem:
                return blind_mem[c.blind_key]
            fp = fingerprint("blind", c.blind_key, c.subset, stat(c.base_path), c.seed, c.lr_c, c.n_folds)
            cp = cpath(c.blind_key, ".npz")
            if cp.exists() and not args.force:
                z = np.load(cp, allow_pickle=False)
                if str(z["_fp"]) == fp:
                    meta = json.loads(str(z["_meta"]))
                    sc = Scores(list(meta["names"]), z["S"], meta["kinds"], meta["n_features"], meta["rep_auc"])
                    blind_mem[c.blind_key] = sc
                    return sc
            sc = score_file(base, None, seed=c.seed, C=c.lr_c, n_splits=c.n_folds, n_rep=n_rep, fold_seed=fold_seed,
                            alphas=alphas, runner=runner)  # fmt: skip
            cache_dir.mkdir(parents=True, exist_ok=True)
            meta = {"names": sc.names, "kinds": sc.kinds, "n_features": sc.n_features, "rep_auc": sc.rep_auc}
            np.savez_compressed(cp, S=sc.S, _fp=np.array(fp), _meta=np.array(json.dumps(meta)))
            blind_mem[c.blind_key] = sc
            return sc

        for i, c in enumerate(conds, 1):
            fp = fingerprint("ft", c.key, c.subset, stat(c.ft_path), stat(c.base_path), c.seed, c.lr_c, c.n_folds)
            cp = cpath(c.key, ".json")
            if cp.exists() and not args.force:
                try:
                    d = json.loads(cp.read_text())
                except json.JSONDecodeError:
                    d = {}
                if d.get("fingerprint") == fp:
                    results[c.key] = d["result"]
                    print(f"[{i}/{len(conds)}] {c.key}: cached", flush=True)
                    continue
            t1 = time.time()
            try:
                ft, base = rv.load_pair(c)
                E = rv.lens_steps(ft.names)
                sc = score_file(ft, base, seed=c.seed, C=c.lr_c, n_splits=c.n_folds, n_rep=n_rep, fold_seed=fold_seed,
                                alphas=alphas, runner=runner)  # fmt: skip
                bsc = blind_scores(c, base)
                y = ft.y.astype(int)
                aliases = resolve_aliases(sc, y, E)
                rep = report(sc, bsc, y, ft.groups, aliases, comparison_list(sc, E, alphas), n_boot=n_boot,
                             boot_seed=boot_seed, runner=runner)  # fmt: skip
                chk = e0_check(e0, c, sc, bsc, aliases, y, args.tol)
            except Exception as e:  # noqa: BLE001 - keep going on data errors, but never on a failed E0 gate
                warnings.warn(f"{c.key} failed: {type(e).__name__}: {e}")
                results[c.key] = {"error": f"{type(e).__name__}: {e}"}
                continue
            if chk.get("status") == "checked" and not chk["ok"] and not args.no_e0_assert:
                raise AssertionError(f"{c.key}: E0 reproduction failed {chk}")
            blocks, _ = build_blocks(ft.names, E)
            rep.update(lens_steps=E, e0_check=chk, has_blind=bsc is not None,
                       block_columns={k: [ft.names[j] for j in v] for k, v in blocks.items()},
                       source={"features": str(c.ft_path), "base": str(c.base_path) if c.base_path else None,
                               "blind_key": c.blind_key, "family": c.family, "tag": c.tag, "epoch": c.epoch,
                               "seed": c.seed, "run_dir": c.run_dir.name, "meta": c.meta})  # fmt: skip
            rv.dump({"fingerprint": fp, "result": rep}, cp)
            results[c.key] = rep
            cmp = rep["comparisons"]
            lt_b = rv.g(cmp, "looptrace_full__vs__best_single_any", "auroc", default={}) or {}
            lg_b = rv.g(cmp, "logit_nll_only__vs__best_single_any", "auroc", default={}) or {}
            print(f"[{i}/{len(conds)}] {c.key}: LT {rep['metrics']['looptrace_full']['auroc']['point']:.4f} "
                  f"dLT-best {lt_b.get('delta', float('nan')):+.4f} (DiD p {lt_b.get('did_p_one_sided', float('nan')):.3f}) "
                  f"| logit-only-best {lg_b.get('delta', float('nan')):+.4f} | e0 {chk.get('status')}"
                  f"{'' if chk.get('ok', True) else ' MISMATCH'} [{time.time() - t1:.0f}s]", flush=True)  # fmt: skip

    ok = {k: v for k, v in results.items() if "metrics" in v}
    summary = {
        "meta": {"version": VERSION, "runs_dir": str(runs), "args": vars(args), "e0_summary": str(e0_path),
                 "e0_settings": {"n_rep": n_rep, "fold_seed": fold_seed, "n_boot": n_boot, "boot_seed": boot_seed},
                 "n_jobs": n_jobs, "runtime_s": round(time.time() - t0, 1), "provenance_rx": PROVENANCE_RX,
                 "notes": ["logit_nll_only / looptrace_logit = gray-box (needs per-step readouts), never black-box",
                           "exit_only: the HF reference Ouro implementation computes all R steps for every token, so a "
                           "timing side channel exists only in runtimes that truly skip steps",
                           "best_single_any / best_zero_label_step are post-hoc argmax choices (favour the baseline)"]},
        "table": {k: table_row(v) for k, v in ok.items()},
        "e0_failures": {k: v["e0_check"] for k, v in ok.items() if v["e0_check"].get("status") == "checked"
                        and not v["e0_check"]["ok"]},
        "errors": {k: v["error"] for k, v in results.items() if "error" in v},
        "conditions": ok,
    }  # fmt: skip
    rv.dump(summary, out_dir / "ablation_summary.json")
    print(f"[ablation] done in {summary['meta']['runtime_s']:.0f}s -> {out_dir / 'ablation_summary.json'}"
          + (f" ({len(summary['errors'])} errors)" if summary["errors"] else ""))


def table_row(rep: dict) -> dict:
    """Compact per-condition row: AUROC of every subset / zero-label score, deltas vs best single with blind DiD."""
    m, cmp = rep["metrics"], rep["comparisons"]
    row: dict = {"n": rep["n"], "n_neg": rep["n_neg"], "lens_steps": rep["lens_steps"], "aliases": rep["aliases"],
                 "e0_check": rep["e0_check"].get("status")}  # fmt: skip
    for n, v in m.items():
        row[f"{n}:auroc"] = v["auroc"]["point"]
    for k, c in cmp.items():
        a = c.get("auroc", {})
        row[f"{k}:delta"] = a.get("delta")
        row[f"{k}:ci95"] = a.get("ci95")
        if "did" in a:
            row[f"{k}:did"] = a["did"]
            row[f"{k}:did_p"] = a["did_p_one_sided"]
        row[f"{k}:verdict"] = verdict(c)
    return row


if __name__ == "__main__":
    main()
