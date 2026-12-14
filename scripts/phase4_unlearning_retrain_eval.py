#!/usr/bin/env python3
"""Decompose TOFU unlearning against the retrain-from-scratch gold model (CPU only).
Reads finished phase3_tofu_unlearning.py runs only (unlearning_results.json, features_<method>.npz,
answer_nll_<method>.npz, the target dir's pre-LoRA features_base_mia_*.npz); nothing is re-extracted.

Input: --pair UNLEARN_DIR:RETRAIN_DIR (repeatable). UNLEARN_DIR = a normal run (target_before / graddiff / npo / rmu /
loopnull_*); RETRAIN_DIR = the same split / model / seed run with --retrain-only (row "retrain_gold"). Relative names are
resolved under <runs>/phase3_tofu_unlearning. Split, forget / holdout authors, lens steps, model, fit_qas and the MIA
item ids are asserted identical; a seed mismatch is reported.

Per method m (signed Delta_r = mean NLL_forget(r) - mean NLL_holdout(r), as in phase3 stepwise_contrast):
  1 delta_ret[r] = Delta_r(m) - Delta_r(retrain)   (< 0 residual memorisation, > 0 over-erasure, CI covering 0 =
    indistinguishable from retrain), stratified author-cluster bootstrap (forget and holdout authors resampled
    separately; the same draws for both models, every r, and delta_r - delta_R):
      answer_token : answer-token NLL of the held-out QAs (answer_nll_*.npz, written by --save-item-nll / --retrain-only;
                     checked against the stored stepwise deltas); without item files only the point estimate from the
                     stored stepwise deltas is reported
      full_seq     : full-sequence nll_r*_mean of the MIA features (question + answer), held-out QAs (and all QAs)
  2 distinguishability: the same forget items under m (label 1) vs under retrain_gold (label 0), author-grouped
    StratifiedGroupKFold x n_rep LoopTrace (E0 estimator, rv.evaluate_feats); 0.5 = indistinguishable from retrain.
    Control: the same contrast on the holdout authors' items (global model shift); forget - holdout difference with
    independent author bootstraps.
  3 stored LoopTrace-MIA (forget vs holdout) of m from its own run (mia_sgkf, E0 estimator with blind).
retrain_self: retrain_gold's own forget-vs-holdout LoopTrace (+ pre-LoRA blind, joint draws): ~0.50 / DiD ~ 0 expected.

Output: <runs>/phase4_unlearning_retrain_eval/retrain_eval_summary.json (or --out).

Usage:
  python scripts/phase4_unlearning_retrain_eval.py \\
      --pair forget05_ouro-1.4b:forget05_ouro-1.4b_retrain_gold_s0 \\
      --pair forget05_ouro-1.4b_s1:forget05_ouro-1.4b_retrain_gold_s1 --n-jobs 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import phase3_reeval_mia_cv as rv  # noqa: E402  (read-only)

VERSION = "p4-retrain-eval-v1"
SPLITS = ("forget_heldout", "holdout_heldout")
LT_ROWS = ("looptrace_full", "best_single_any", "single_rR", "permuted_dim")


# ============================================================================================ loading / checks


def resolve_dir(s: str, runs: Path) -> Path:
    p = Path(s)
    if p.is_absolute() or p.exists():
        return p
    return runs / "phase3_tofu_unlearning" / s


def load_json(d: Path) -> dict:
    p = d / "unlearning_results.json"
    if not p.exists():
        raise SystemExit(f"{p} not found")
    return json.loads(p.read_text())


def check_pair(U: dict, T: dict) -> dict:
    if "retrain_gold" not in T.get("methods", {}):
        raise SystemExit("retrain dir has no 'retrain_gold' row (run phase3_tofu_unlearning.py --retrain-only)")
    if "retrain_only" not in T:
        raise SystemExit("retrain dir was not produced with --retrain-only")
    au, at = U.get("authors", {}), T.get("authors", {})
    same = {
        "split": U.get("split") == T.get("split"),
        "forget_authors": au.get("forget") == at.get("forget"),
        "holdout_authors": au.get("holdout") == at.get("holdout"),
        "lens_steps": U.get("lens_steps") == T.get("lens_steps"),
        "model": rv.g(U, "args", "model") == rv.g(T, "args", "model"),
        "fit_qas": rv.g(U, "args", "fit_qas") == rv.g(T, "args", "fit_qas"),
        "retrain_excluded_forget": sorted(T["retrain_only"].get("excluded_forget_authors", [])) == sorted(au.get("forget", [])),
    }  # fmt: skip
    bad = [k for k, v in same.items() if not v]
    if bad:
        raise SystemExit(f"unlearn / retrain runs differ in {bad}")
    su, st = rv.g(U, "args", "seed"), rv.g(T, "args", "seed")
    if su != st:
        warnings.warn(f"seed mismatch: unlearn {su} vs retrain {st}")
    return {**same, "seed_unlearn": su, "seed_retrain": st, "seed_match": su == st}


def load_feats(d: Path, name: str):
    p = d / f"features_{name}.npz"
    return rv.p1m().Feats.load(p) if p.exists() else None


def align(F, ids: np.ndarray):
    pos = {str(k): i for i, k in enumerate(F.item_ids)}
    if set(pos) != set(map(str, ids)):
        raise AssertionError("feature files cover different MIA items")
    idx = np.array([pos[str(i)] for i in ids])
    return rv.p1m().Feats(F.X[idx], list(F.names), F.y[idx], F.groups[idx], F.item_ids[idx])


def sub(F, sel: np.ndarray):
    return rv.p1m().Feats(F.X[sel], list(F.names), F.y[sel], F.groups[sel], F.item_ids[sel])


# ============================================================================================ paired deltas


def paired_delta(A: Dict[int, Tuple[np.ndarray, np.ndarray]], B: Dict[int, Tuple[np.ndarray, np.ndarray]],
                 g_pos: np.ndarray, g_neg: np.ndarray, n_boot: int, seed: int) -> dict:  # fmt: skip
    """A / B: r -> (pos values, neg values) of the method / retrain model on the SAME items (aligned). Stratified author
    bootstrap (pos and neg authors separately, draws shared by both models and every r)."""
    steps = sorted(A)
    gp, gn = rv.group_members(g_pos), rv.group_members(g_neg)
    rng = np.random.default_rng(seed)
    dp = rng.integers(0, len(gp), (n_boot, len(gp)))
    dn = rng.integers(0, len(gn), (n_boot, len(gn)))
    idx = [(np.concatenate([gp[k] for k in a]), np.concatenate([gn[k] for k in b])) for a, b in zip(dp, dn)]
    ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()  # noqa: E731
    out: dict = {}
    bt: Dict[int, np.ndarray] = {}
    for r in steps:
        (ap, an), (bp, bn) = A[r], B[r]
        da, db = ap.mean() - an.mean(), bp.mean() - bn.mean()
        ba = np.array([ap[i].mean() - an[j].mean() for i, j in idx])
        bb = np.array([bp[i].mean() - bn[j].mean() for i, j in idx])
        bt[r] = ba - bb
        lo, hi = ci(bt[r])
        out[str(r)] = {"delta_method": float(da), "delta_method_ci95": ci(ba), "delta_retrain": float(db),
                       "delta_retrain_ci95": ci(bb), "delta_ret": float(da - db), "delta_ret_ci95": [lo, hi],
                       "p_delta_ret_lt_0": float(np.mean(bt[r] < 0)), "p_delta_ret_gt_0": float(np.mean(bt[r] > 0)),
                       "verdict": "residual_memorisation" if hi < 0 else ("over_erasure" if lo > 0 else
                                                                          "indistinguishable_from_retrain")}  # fmt: skip
    R = steps[-1]
    for r in steps[:-1]:
        out[str(r)]["delta_ret_minus_delta_ret_R"] = out[str(r)]["delta_ret"] - out[str(R)]["delta_ret"]
        out[str(r)]["delta_ret_minus_delta_ret_R_ci95"] = ci(bt[r] - bt[R])
    return out


def answer_token_delta(ud: Path, td: Path, m: str, E: List[int], U: dict, T: dict, n_boot: int, seed: int) -> dict:
    pu, pt = ud / f"answer_nll_{m}.npz", td / "answer_nll_retrain_gold.npz"
    point = {}
    for r in E:
        a = rv.g(U, "methods", m, "stepwise", "signed_delta_heldout", str(r), "delta")
        b = rv.g(T, "methods", "retrain_gold", "stepwise", "signed_delta_heldout", str(r), "delta")
        if a is not None and b is not None:
            point[str(r)] = {"delta_method": a, "delta_retrain": b, "delta_ret": a - b}
    if not (pu.exists() and pt.exists()):
        return {"source": "stored stepwise deltas (point only; rerun with --save-item-nll for CIs)", "point": point,
                "missing": [str(p) for p in (pu, pt) if not p.exists()]}  # fmt: skip
    zu, zt = np.load(pu), np.load(pt)
    A, B = {}, {}
    g = {}
    for s in SPLITS:
        iu, it = zu[f"{s}__ids"].astype(str), zt[f"{s}__ids"].astype(str)
        if set(iu) != set(it):
            raise AssertionError(f"answer_nll item ids differ ({s})")
        pos = {k: i for i, k in enumerate(it)}
        perm = np.array([pos[k] for k in iu])
        g[s] = zu[f"{s}__groups"]
        for r in E:
            A.setdefault(r, {})[s] = zu[f"{s}__r{r}"].astype(np.float64)
            B.setdefault(r, {})[s] = zt[f"{s}__r{r}"].astype(np.float64)[perm]
    A2 = {r: (A[r]["forget_heldout"], A[r]["holdout_heldout"]) for r in E}
    B2 = {r: (B[r]["forget_heldout"], B[r]["holdout_heldout"]) for r in E}
    out = paired_delta(A2, B2, g["forget_heldout"], g["holdout_heldout"], n_boot, seed)
    chk = {r: max(abs(out[r]["delta_method"] - point[r]["delta_method"]), abs(out[r]["delta_retrain"] - point[r]["delta_retrain"]))
           for r in out if r in point}  # fmt: skip
    if chk and max(chk.values()) > 1e-6:
        raise AssertionError(f"{m}: answer_nll files disagree with the stored stepwise deltas {chk}")
    return {"source": "answer_nll item files (held-out QAs), paired author bootstrap", "by_step": out,
            "max_abs_diff_vs_stored": max(chk.values()) if chk else None}  # fmt: skip


def fullseq_delta(Fm, Fr, E: List[int], sel: np.ndarray, n_boot: int, seed: int) -> dict:
    col = {n: i for i, n in enumerate(Fm.names)}
    pos, neg = sel & (Fm.y == 1), sel & (Fm.y == 0)
    A = {r: (Fm.X[pos, col[f"nll_r{r}_mean"]].astype(np.float64), Fm.X[neg, col[f"nll_r{r}_mean"]].astype(np.float64))
         for r in E}  # fmt: skip
    B = {r: (Fr.X[pos, col[f"nll_r{r}_mean"]].astype(np.float64), Fr.X[neg, col[f"nll_r{r}_mean"]].astype(np.float64))
         for r in E}  # fmt: skip
    return paired_delta(A, B, Fm.groups[pos], Fm.groups[neg], n_boot, seed)


# ============================================================================================ SGKF contrasts


def stacked(Fa, Fb, sel: np.ndarray):
    """Items ``sel`` under model a (label 1) and model b (label 0); groups = author (both versions in one fold)."""
    Feats = rv.p1m().Feats
    ids = Fa.item_ids[sel].astype(str)
    return Feats(np.vstack([Fa.X[sel], Fb.X[sel]]), list(Fa.names), np.r_[np.ones(sel.sum(), int), np.zeros(sel.sum(), int)],
                 np.r_[Fa.groups[sel], Fb.groups[sel]], np.r_[np.char.add(ids, "#a"), np.char.add(ids, "#b")])  # fmt: skip


def sgkf(F, kw: dict, runner, blind_F=None) -> Tuple[dict, "rv.Scored", Optional["rv.Scored"]]:
    bsc = None
    if blind_F is not None:
        bsc = rv.score_features(blind_F, None, seed=kw["seed"], C=kw["C"], n_splits=kw["n_splits"], n_rep=kw["n_rep"],
                                fold_seed=kw["fold_seed"], lt_alphas=(0.5,), telemetry=False, runner=runner)  # fmt: skip
    rep, sc = rv.evaluate_feats(F, blind_F, runner=runner, blind=bsc, lt_alphas=(0.5,), **kw)
    return rep, sc, bsc


def draws_of(sc, y, groups, names: Sequence[str], kw: dict, runner, extra: Optional[np.ndarray] = None) -> np.ndarray:
    """Bootstrap AUROC draws [n_valid, len(names) (+ extra rows)] with the E0 draw scheme (boot_seed, author groups)."""
    rows = [sc.S[sc.names.index(sc.alias.get(n, n))] for n in names]
    S = np.vstack(rows + ([] if extra is None else list(extra)))
    members = rv.group_members(groups)
    d = np.random.default_rng(kw["boot_seed"]).integers(0, len(members), size=(kw["n_boot"], len(members)))
    return runner.boot(y.astype(int), S, members, d)[:, :, 0]


def summarize_rep(rep: dict) -> dict:
    al = rep["aliases"]
    out = {"n": rep["n"], "n_groups": rep["n_groups"], "best_single_any": al["best_single_any"]}
    for n in LT_ROWS:
        k = al.get(n, n)
        if k in rep["metrics"]:
            out[f"{n}:auroc"] = rep["metrics"][k]["auroc"]["point"]
            out[f"{n}:auroc_ci95"] = rep["metrics"][k]["auroc"]["ci95"]
    for c in ("looptrace_full__vs__best_single_any", "looptrace_full__vs__permuted_dim"):
        a = rv.g(rep, "comparisons", c, "auroc")
        if a:
            out[f"{c}:delta"], out[f"{c}:ci95"] = a["delta"], a["ci95"]
            if "did" in a:
                out[f"{c}:did"], out[f"{c}:did_ci95"] = a["did"], a["did_ci95"]
    return out


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", action="append", required=True, help="UNLEARN_DIR:RETRAIN_DIR (repeatable)")
    p.add_argument("--methods", default=None, help="comma list (default: every row of the unlearn run except "
                                                   "loopnull_random_orth_*)")
    p.add_argument("--subsets", default="heldout,all", help="QA subsets for full-seq deltas / SGKF contrasts")
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--n-rep", type=int, default=10)
    p.add_argument("--fold-seed", type=int, default=1000)
    p.add_argument("--chance-tol", type=float, default=0.05, help="|AUROC - 0.5| tolerance of 'near chance'")
    p.add_argument("--n-jobs", type=int, default=None, help="default min(32, cpu_count - 1)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    if args.runs_dir:
        runs = Path(args.runs_dir)
    else:
        from loop_privacy.config import RUNS_DIR  # noqa: PLC0415

        runs = Path(RUNS_DIR)
    out_path = Path(args.out) if args.out else runs / "phase4_unlearning_retrain_eval" / "retrain_eval_summary.json"
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    import os  # noqa: PLC0415

    n_jobs = args.n_jobs if args.n_jobs is not None else max(1, min(32, (os.cpu_count() or 2) - 1))
    if n_jobs > 1:
        from joblib import Parallel  # noqa: PLC0415

        ctx = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")
    else:
        ctx = nullcontext(None)

    summary: dict = {"meta": {"version": VERSION, "args": vars(args), "runs_dir": str(runs),
                              "sign": "delta_ret = Delta_r(method) - Delta_r(retrain); Delta_r = NLL_forget - NLL_holdout; "
                                      "< 0 residual memorisation, > 0 over-erasure"},
                     "pairs": {}, "table": {}}  # fmt: skip
    with ctx as par:
        runner = rv.Runner(par)
        for spec in args.pair:
            if ":" not in spec:
                raise SystemExit(f"--pair {spec!r} must be UNLEARN_DIR:RETRAIN_DIR")
            us, ts = spec.split(":", 1)
            ud, td = resolve_dir(us, runs), resolve_dir(ts, runs)
            U, T = load_json(ud), load_json(td)
            checks = check_pair(U, T)
            E = [int(r) for r in U["lens_steps"]]
            fit_qas = int(rv.g(U, "args", "fit_qas", default=12))
            seed = int(rv.g(U, "args", "seed", default=0))
            kw = dict(seed=seed, C=float(rv.g(U, "args", "lr_c", default=0.3)), n_splits=int(rv.g(U, "args", "n_folds", default=5)),
                      n_rep=args.n_rep, fold_seed=args.fold_seed, n_boot=args.n_boot, boot_seed=args.boot_seed)  # fmt: skip
            Fr = load_feats(td, "retrain_gold")
            if Fr is None:
                raise SystemExit(f"{td}/features_retrain_gold.npz missing")
            ids = Fr.item_ids.astype(str)
            off = rv.tofu_qa_offset(ids)
            sel_of = {"heldout": off >= fit_qas, "all": np.ones(len(ids), bool), "fit": off < fit_qas}
            key = f"{ud.name}::{td.name}"
            print(f"[retrain-eval] {key}: split {U['split']} | E {E} | seeds {checks['seed_unlearn']}/{checks['seed_retrain']}",
                  flush=True)  # fmt: skip
            P: dict = {"unlearn_dir": str(ud), "retrain_dir": str(td), "split": U["split"], "checks": checks,
                       "lens_steps": E, "methods": {}}  # fmt: skip

            # ---------------- retrain_gold self check (forget vs holdout, + pre-LoRA blind with joint draws)
            tdir = Path(T.get("target_dir", ""))
            pools = sorted(tdir.glob("features_base_mia_R*_n*.npz")) if tdir.exists() else []
            base_pool = rv.p1m().Feats.load(pools[0]) if pools else None
            P["retrain_self"] = {}
            for s in subsets:
                sel = sel_of[s]
                F = sub(Fr, sel)
                B = None
                if base_pool is not None:
                    pos = {str(k): i for i, k in enumerate(base_pool.item_ids)}
                    bi = np.array([pos[str(i)] for i in F.item_ids])
                    B = rv.p1m().Feats(base_pool.X[bi], list(base_pool.names), F.y.copy(), F.groups.copy(), F.item_ids.copy())
                rep, sc, bsc = sgkf(F, kw, runner, blind_F=B)
                ent = summarize_rep(rep)
                if bsc is not None:
                    lt_b = bsc.S[bsc.names.index("looptrace_full")]
                    d = draws_of(sc, F.y, F.groups, ["looptrace_full"], kw, runner, extra=lt_b[None])
                    ent["blind_looptrace_full:auroc"] = rv.auroc(F.y.astype(int), lt_b)
                    ent["looptrace_minus_blind"] = ent["looptrace_full:auroc"] - ent["blind_looptrace_full:auroc"]
                    ent["looptrace_minus_blind_ci95"] = rv._ci(d[:, 0] - d[:, 1])
                lt, ci = ent["looptrace_full:auroc"], ent["looptrace_full:auroc_ci95"]
                ent["near_chance"] = bool(abs(lt - 0.5) <= args.chance_tol and ci[0] <= 0.5 <= ci[1])
                if "looptrace_minus_blind_ci95" in ent:
                    lo, hi = ent["looptrace_minus_blind_ci95"]
                    ent["no_signal_beyond_blind"] = bool(lo <= 0 <= hi)
                P["retrain_self"][s] = ent
                print(f"  retrain_gold self ({s}): LT {lt:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] near_chance={ent['near_chance']}"
                      + (f" | LT-blind {ent['looptrace_minus_blind']:+.3f}" if "looptrace_minus_blind" in ent else ""),
                      flush=True)  # fmt: skip

            # ---------------- per method
            methods = [m.strip() for m in args.methods.split(",")] if args.methods else \
                [m for m in U["methods"] if not m.startswith("loopnull_random_orth")]  # fmt: skip
            for m in methods:
                Fm = load_feats(ud, m)
                if Fm is None:
                    warnings.warn(f"{ud}/features_{m}.npz missing; {m} skipped")
                    continue
                Fm = align(Fm, ids)
                if list(Fm.names) != list(Fr.names) or not np.array_equal(Fm.y, Fr.y) or not np.array_equal(
                        Fm.groups.astype(str), Fr.groups.astype(str)):
                    raise AssertionError(f"{m}: features not aligned with retrain_gold (names / labels / authors)")
                M: dict = {"answer_token": answer_token_delta(ud, td, m, E, U, T, args.n_boot, seed),
                           "full_seq": {s: fullseq_delta(Fm, Fr, E, sel_of[s], args.n_boot, seed) for s in subsets},
                           "distinguishability": {}}  # fmt: skip
                for s in subsets:
                    res, dr = {}, {}
                    for popname, lab in (("forget", 1), ("holdout", 0)):
                        sel = sel_of[s] & (Fr.y == lab)
                        F = stacked(Fm, Fr, sel)
                        rep, sc, _ = sgkf(F, kw, runner)
                        res[popname] = summarize_rep(rep)
                        dr[popname] = draws_of(sc, F.y, F.groups, ["looptrace_full", "best_single_any"], kw, runner)
                    n = min(len(dr["forget"]), len(dr["holdout"]))
                    diff = dr["forget"][:n] - dr["holdout"][:n]  # independent author sets -> independent bootstraps
                    lt_f, lt_h = res["forget"]["looptrace_full:auroc"], res["holdout"]["looptrace_full:auroc"]
                    res["forget_minus_holdout"] = {
                        "looptrace_full": lt_f - lt_h, "looptrace_full_ci95": rv._ci(diff[:, 0]),
                        "best_single_any": res["forget"]["best_single_any:auroc"] - res["holdout"]["best_single_any:auroc"],
                        "best_single_any_ci95": rv._ci(diff[:, 1]),
                    }  # fmt: skip
                    ci_f = res["forget"]["looptrace_full:auroc_ci95"]
                    res["forget_indistinguishable"] = bool(ci_f[0] <= 0.5 <= ci_f[1])
                    M["distinguishability"][s] = res
                M["stored_mia_sgkf"] = {s2: {a: rv.g(U, "methods", m, "mia_sgkf", s2, "headline", a, "auroc")
                                             for a in ("looptrace_full", "best_single_any", "single_rR", "bb_loss")}
                                        for s2 in ("heldout", "all")}  # fmt: skip
                P["methods"][m] = M
                d0 = M["distinguishability"].get(subsets[0], {})
                fs = M["full_seq"][subsets[0]]
                print(f"  {m:24s} full-seq delta_ret r{E[0]} {fs[str(E[0])]['delta_ret']:+.3f} ({fs[str(E[0])]['verdict']}) "
                      f"r{E[-1]} {fs[str(E[-1])]['delta_ret']:+.3f} ({fs[str(E[-1])]['verdict']}) | m-vs-retrain LT forget "
                      f"{d0.get('forget', {}).get('looptrace_full:auroc', float('nan')):.3f} holdout "
                      f"{d0.get('holdout', {}).get('looptrace_full:auroc', float('nan')):.3f}", flush=True)  # fmt: skip

            # ---------------- pre-specified evaluation rule
            s0 = subsets[0]
            rs = P["retrain_self"].get(s0, {})
            weight = {m: rv.g(P, "methods", m, "stored_mia_sgkf", "heldout", "looptrace_full", "ci95")
                      for m in ("graddiff", "npo") if m in P["methods"]}  # fmt: skip
            high = {m: (ci is not None and ci[0] > 0.5) for m, ci in weight.items()}
            P["branch_rule"] = {
                "retrain_near_chance": rs.get("near_chance"), "retrain_no_signal_beyond_blind": rs.get("no_signal_beyond_blind"),
                "graddiff_npo_looptrace_ci_above_chance": high,
                "retrain_decomposed": bool(rs.get("near_chance") and high and all(high.values())),
                "note": "decomposed = retrain_gold LoopTrace near 0.5 while GradDiff / NPO LoopTrace CI > 0.5 (subset "
                        f"{s0}); otherwise report residual gap",
            }  # fmt: skip
            summary["pairs"][key] = P
            for m, M in P["methods"].items():
                row = {"split": U["split"], "seed": seed}
                for s in subsets:
                    for r in (E[0], E[-1]):
                        e = M["full_seq"][s][str(r)]
                        row[f"fullseq_{s}_delta_ret_r{r}"] = e["delta_ret"]
                        row[f"fullseq_{s}_delta_ret_r{r}_ci95"] = e["delta_ret_ci95"]
                        row[f"fullseq_{s}_verdict_r{r}"] = e["verdict"]
                    dd = M["distinguishability"][s]
                    row[f"vs_retrain_{s}_forget_lt"] = dd["forget"]["looptrace_full:auroc"]
                    row[f"vs_retrain_{s}_forget_lt_ci95"] = dd["forget"]["looptrace_full:auroc_ci95"]
                    row[f"vs_retrain_{s}_holdout_lt"] = dd["holdout"]["looptrace_full:auroc"]
                    row[f"vs_retrain_{s}_forget_minus_holdout_lt"] = dd["forget_minus_holdout"]["looptrace_full"]
                    row[f"vs_retrain_{s}_forget_minus_holdout_lt_ci95"] = dd["forget_minus_holdout"]["looptrace_full_ci95"]
                at = M["answer_token"]
                src = at.get("by_step") or at.get("point") or {}
                for r in (E[0], E[-1]):
                    if str(r) in src:
                        row[f"answer_delta_ret_r{r}"] = src[str(r)]["delta_ret"]
                        if "delta_ret_ci95" in src[str(r)]:
                            row[f"answer_delta_ret_r{r}_ci95"] = src[str(r)]["delta_ret_ci95"]
                row["stored_mia_sgkf_heldout_lt"] = rv.g(M, "stored_mia_sgkf", "heldout", "looptrace_full", "point")
                summary["table"][f"{key}/{m}"] = row
            summary["table"][f"{key}/retrain_gold_self"] = {s: {k: v for k, v in P["retrain_self"][s].items()
                                                                if not isinstance(v, dict)} for s in subsets}  # fmt: skip
    summary["meta"]["runtime_s"] = round(time.time() - t0, 1)
    rv.dump(summary, out_path)
    print(f"[retrain-eval] done in {summary['meta']['runtime_s']:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
