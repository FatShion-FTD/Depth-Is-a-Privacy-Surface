#!/usr/bin/env python3
"""CPU post-hoc audits (no GPU, computed directly from cached feature files):
DiD sensitivity, nested-CV C selection, supervised pre-FT reference / all-step baselines,
LoopTrace feature weights, TPR@1%FPR, and utility-matched RQ2 aggregates.

Every number is recomputed from the cached feature files with the E0 estimator (phase3_reeval_mia_cv, read-only):
StratifiedGroupKFold(n_folds, shuffle) x n_rep, OOF averaged, the same fold seeds / C / lr seed, and the E0 author/sender
cluster bootstrap (same boot_seed -> the SAME draws as E0). The matched-r* DiD therefore reproduces E0 exactly; the
reproduction error is stored per condition (``e0_check``).

Parts (--parts, default all):
  did          three DiD variants side by side for every main + appendix condition (--scope main|all):
               (a) matched  : Delta_pre = LT_pre - single_pre(r*_FT)             (current E0 / paper rule)
               (b) indep    : Delta_pre = LT_pre - single_pre(r*_pre)            (pre-FT best step chosen on pre-FT)
               (b2) indep_boot: Delta_pre = LT_pre - max_r single_pre(r) inside every bootstrap draw
               (c) trunc    : DiD = Delta_FT - max(0, Delta_pre_matched)          (negative pre-FT bias never helps)
               each with the triple-criterion verdict (CI(Delta_FT) > 0, DiD one-sided p < .05, DiD CI > 0) and
               robust counts per main cell; plus raw pre-FT LoopTrace / single-step AUROCs (+ CI, TPR@1%).
               reference baselines (main looped models x TOFU-Auth / Enron, added to the same joint bootstrap):
               all_steps (all single-step blocks), sref_r{r} = [FT single_r, pre-FT single_r, FT - pre-FT] (supervised
               single step + pre-FT reference), ltref = [FT LT, pre-FT LT, difference] (information-set-matched
               LoopTrace + reference), unsupervised multi-step scores (mean_r Min-K%++, mean_r -NLL, -(NLL_R - NLL_1),
               mean_r oracle reference) vs their endpoint counterparts, TPR@1%FPR with CI.
  nested       nested CV over C in --c-grid (inner StratifiedGroupKFold on each outer training fold) + the fixed-C grid,
               main conditions only: Delta_best, matched DiD and verdict per C and for nested C; selected-C frequencies.
  weights      standardized LoopTrace logistic-regression weights (full-data fit, E0 C): top features, |coef| mass per
               block (single r1 / single rR / step dynamics / exit), opposite-sign r1-vs-rR pairs ("self-reference").
  json         zero-recompute tables from the E0 summaries: TPR@1%FPR of every condition with
               min_resolvable_fpr <= 0.01, and the zero-label Ref.(dagger) at r* (Huginn r*=8) and at every step.
  rq2          every phase4_tofu_* / phase5_unlearn_um_* run paired with its same-split/model/seed retrain_gold:
               Delta AUROC(r) = AUROC_unlearn(r) - AUROC_retrain(r) (single r=1..R, LoopTrace, bb_loss; same items, joint
               author bootstrap), answer-token delta_ret(r) CI widths, TOST at r=R (margins --tost-margins), utility
               (retain NLL / ROUGE-L, forget ROUGE-L held-out / fit) relative to retrain_gold, seed aggregates.

Outputs: <out-dir>/{did_ref,nested_c,weights,json_tables,rq2_unlearning}.json + summary.json; per-item caches under
<out-dir>/cache (OOF npz + per-condition JSON; skip-if-done, --force recomputes).

Usage:
  python scripts/phase5_cpu_audits.py --list
  python scripts/phase5_cpu_audits.py --n-jobs 32                       # everything
  python scripts/phase5_cpu_audits.py --parts did --scope main --n-jobs 32
  python scripts/phase5_cpu_audits.py --parts json,weights,rq2 --n-jobs 16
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
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import make_acl_tables as mat  # noqa: E402  (read-only: condition registry, main cells, verdict rule)
import phase3_reeval_mia_cv as rv  # noqa: E402  (read-only: E0 estimator)

VERSION = "p5-cpu-v1"
PARTS = ("did", "nested", "weights", "json", "rq2")
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
RQ2_METHODS = ("graddiff", "npo", "loopnull_unlearn", "gated_loopnull", "rmu", "target_before")
RQ2_DIR_RX = re.compile(r"^(phase4_tofu|phase5_unlearn_um)_(forget\d+)_(ouro-[0-9.]+b)_(.+)_s(\d+)$")
UTIL_KEYS = ("retain_eval_nll", "retain_eval_rougeL_recall", "forget_heldout_rougeL_recall", "forget_fit_rougeL_recall",
             "forget_heldout_nll", "forget_fit_nll", "holdout_heldout_nll", "holdout_heldout_rougeL_recall")  # fmt: skip


# ============================================================================================ small helpers


def safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", key)


def arr_hash(*arrs) -> str:
    h = hashlib.sha1()
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a).astype(str)).tobytes())
    return h.hexdigest()[:12]


def ci(v) -> List[float]:
    return rv._ci(np.asarray(v))


def dstat(pt: float, draws: np.ndarray) -> dict:
    return {"delta": float(pt), "ci95": ci(draws), "p_one_sided": float(np.mean(draws <= 0))}


def verdict(d_ft_draws: np.ndarray, did_draws: Optional[np.ndarray]) -> str:
    d = {"ci": ci(d_ft_draws)}
    if did_draws is not None:
        d.update(did_p=float(np.mean(did_draws <= 0)), did_ci=ci(did_draws))
    return mat.verdict(d)


def load_cached(path: Path, fp: str, force: bool) -> Optional[dict]:
    if force or not path.exists():
        return None
    try:
        d = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return d.get("result") if d.get("fingerprint") == fp else None


def save_cached(path: Path, fp: str, result: dict) -> None:
    rv.dump({"fingerprint": fp, "result": result}, path)


def file_sig(p: Optional[Path]) -> list:
    if p is None or not Path(p).exists():
        return [str(p), None]
    st = Path(p).stat()
    return [str(p), st.st_size, int(st.st_mtime)]


# ============================================================================================ OOF engine (cached)


class Engine:
    """E0 OOF scores (rv.cv_task: SGKF x n_rep, repeat-averaged) with an npz cache per tag + E0 cluster bootstrap."""

    def __init__(self, runner, cache: Path, *, n_rep: int, fold_seed: int, n_boot: int, boot_seed: int, force: bool):
        self.runner, self.cache = runner, cache / "oof"
        self.n_rep, self.fold_seed, self.n_boot, self.boot_seed, self.force = n_rep, fold_seed, n_boot, boot_seed, force

    def oof(self, tag: str, sets: Dict[str, np.ndarray], y, g, *, C: float, n_splits: int, lr_seed: int,
            sig: str) -> Dict[str, np.ndarray]:  # fmt: skip
        fp = hashlib.sha1(json.dumps([tag, sig, C, n_splits, self.n_rep, self.fold_seed, len(y)]).encode()).hexdigest()[:10]
        path = self.cache / f"{safe(tag)}__{fp}.npz"
        have: Dict[str, np.ndarray] = {}
        if path.exists() and not self.force:
            with np.load(path) as z:
                have = {k: z[k] for k in z.files}
        todo = [n for n in sets if n not in have]
        if todo:
            tasks = [(sets[n], y, g, "sgkf", n_splits, self.fold_seed + k, C, lr_seed) for n in todo for k in range(self.n_rep)]
            outs = self.runner.cv(tasks)
            for j, n in enumerate(todo):
                have[n] = np.mean([outs[j * self.n_rep + k][0] for k in range(self.n_rep)], axis=0)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp.npz")
            np.savez(tmp, **have)
            tmp.replace(path)
        return {n: have[n] for n in sets}

    def boot(self, y, groups, S: np.ndarray, n_boot: Optional[int] = None) -> np.ndarray:
        """[n_valid, n_rows, 4] (AUROC, TPR@5/1/0.1%) with the E0 draw scheme."""
        members = rv.group_members(groups)
        draws = np.random.default_rng(self.boot_seed).integers(0, len(members), size=(n_boot or self.n_boot, len(members)))
        return self.runner.boot(y.astype(int), S, members, draws)


def metric_block(y, S_row: np.ndarray, bt_row: np.ndarray, n_neg: int) -> dict:
    pt = rv.fast_metrics(y, S_row)
    out = {"auroc": {"point": float(pt[0]), "ci95": ci(bt_row[:, 0])}}
    if 1.0 / max(n_neg, 1) <= 0.01 + 1e-12:
        out["tpr_at_1pct_fpr"] = {"point": float(pt[2]), "ci95": ci(bt_row[:, 2])}
    return out


# ============================================================================================ registry


def load_registry(runs: Path, families=("K1", "K2", "K3", "CORE")):
    P3 = mat.load_json(runs / mat.SOURCES["P3"])
    P4 = mat.load_json(runs / mat.SOURCES["P4"])
    C3, C4 = mat.load_conditions(P3, "P3"), mat.load_conditions(P4, "P4")
    C = {**C3, **C4}
    try:
        main = mat.rq1_main(C)
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"make_acl_tables.rq1_main failed ({e}); main cells unavailable")
        main = {}
    import phase4_feature_ablation as fa  # noqa: PLC0415  (read-only; phase4 family patterns)

    conds = {c.key: c for c in fa.discover_conditions(runs, list(families))}
    reps = {k: (P3 if k in C3 else P4)["conditions"][k] for k in C}
    return C, main, conds, reps, {"P3": P3["meta"]["args"], "P4": P4["meta"]["args"]}


def main_keys(main: dict) -> Dict[str, Tuple[str, str, int]]:
    return {k: cell for cell, a in main.items() if a for k in a["keys"]}


def ref_scope(e: dict) -> bool:
    return e["model"] in mat.LOOPED and e["dom"] in ("tofu", "enron")


# ============================================================================================ part did (+ reference baselines)


def zero_label(F, E: List[int], prefix: str = "") -> Dict[str, np.ndarray]:
    col = {n: i for i, n in enumerate(F.names)}
    c = lambda n: F.X[:, col[n]].astype(np.float64)  # noqa: E731
    R, r1 = E[-1], E[0]
    out = {"bb_loss": -c(f"nll_r{R}_mean"), "bb_minkpp20": c(f"minkpp20_r{R}"),
           "mean_minkpp20": np.mean([c(f"minkpp20_r{r}") for r in E], axis=0),
           "mean_negnll": -np.mean([c(f"nll_r{r}_mean") for r in E], axis=0),
           "dnll_r1_rR": -(c(f"nll_r{R}_mean") - c(f"nll_r{r1}_mean"))}  # fmt: skip
    for r in E:
        out[f"neg_nll_r{r}"] = -c(f"nll_r{r}_mean")
        out[f"minkpp20_r{r}"] = c(f"minkpp20_r{r}")
    return {prefix + k: v for k, v in out.items()}


def oracle_scores(F, B, E: List[int]) -> Dict[str, np.ndarray]:
    col = {n: i for i, n in enumerate(F.names)}
    o = {f"oracle_ref_r{r}": -(F.X[:, col[f"nll_r{r}_mean"]] - B.X[:, col[f"nll_r{r}_mean"]]).astype(np.float64) for r in E}
    o["oracle_ref"] = o[f"oracle_ref_r{E[-1]}"]
    o["oracle_mean"] = np.mean([o[f"oracle_ref_r{r}"] for r in E], axis=0)
    return o


def build_sets(F, B, E: List[int], extended: bool):
    names = list(F.names)
    cols = rv.p1m().family_columns(names, E)
    singles = {r: rv.single_cols(names, r) for r in E}
    if singles[E[0]] != cols["single_r1"] or singles[E[-1]] != cols["single_rR"]:
        raise AssertionError("single-step column reconstruction differs from phase1_mia_k123.family_columns")
    X, Bx = F.X.astype(np.float64), B.X.astype(np.float64)
    ft = {f"single_r{r}": X[:, singles[r]] for r in E}
    ft["looptrace_full"] = X[:, cols["full"]]
    bl = {f"single_r{r}": Bx[:, singles[r]] for r in E}
    bl["looptrace_full"] = Bx[:, cols["full"]]
    if extended:
        allc = sorted(set().union(*map(set, singles.values())))
        ft["all_steps"], bl["all_steps"] = X[:, allc], Bx[:, allc]
        for r in E:
            s = singles[r]
            ft[f"sref_r{r}"] = np.hstack([X[:, s], Bx[:, s], X[:, s] - Bx[:, s]])
        f = cols["full"]
        ft["ltref"] = np.hstack([X[:, f], Bx[:, f], X[:, f] - Bx[:, f]])
    return ft, bl


def eval_condition(c, e: dict, eng: Engine, *, extended: bool) -> dict:
    ft, base = rv.load_pair(c)
    if base is None:
        return {"skipped": "no aligned pre-fine-tuning features"}
    E = rv.lens_steps(ft.names)
    y, g = ft.y.astype(int), ft.groups
    sig_ft = arr_hash(ft.item_ids, y, g) + json.dumps(file_sig(c.ft_path))
    sig_b = arr_hash(base.item_ids, y, g) + json.dumps(file_sig(c.base_path))
    sets_ft, sets_bl = build_sets(ft, base, E, extended)
    kw = dict(C=c.lr_c, n_splits=c.n_folds, lr_seed=c.seed)
    oof_ft = eng.oof(c.key, sets_ft, y, g, sig=sig_ft, **kw)
    oof_bl = eng.oof(c.blind_key or f"BLIND/{c.key}", sets_bl, y, g, sig=sig_b, **kw)
    rows: Dict[str, np.ndarray] = {**oof_ft, **{f"blind:{k}": v for k, v in oof_bl.items()}}
    rows.update(zero_label(ft, E))
    rows.update(zero_label(base, E, "blind:"))
    if extended:
        rows.update(oracle_scores(ft, base, E))
    names = list(rows)
    S = np.stack([rows[n] for n in names])
    bt = eng.boot(y, g, S)
    ix = {n: i for i, n in enumerate(names)}
    pt = {n: rv.auroc(y, rows[n]) for n in names}
    A = lambda n: bt[:, ix[n], 0]  # noqa: E731
    n_neg = int(len(y) - y.sum())
    singles = [f"single_r{r}" for r in E]
    r_ft = max(singles, key=pt.get)  # E0 alias rule (first maximum in step order)
    r_pre = max(singles, key=lambda n: pt[f"blind:{n}"])
    d_ft_pt, d_ft = pt["looptrace_full"] - pt[r_ft], A("looptrace_full") - A(r_ft)
    pre_a_pt, pre_a = pt["blind:looptrace_full"] - pt[f"blind:{r_ft}"], A("blind:looptrace_full") - A(f"blind:{r_ft}")
    pre_b_pt, pre_b = pt["blind:looptrace_full"] - pt[f"blind:{r_pre}"], A("blind:looptrace_full") - A(f"blind:{r_pre}")
    bl_single = np.stack([A(f"blind:{s}") for s in singles], 1)
    pre_b2 = A("blind:looptrace_full") - bl_single.max(1)
    pre_b2_pt = pt["blind:looptrace_full"] - max(pt[f"blind:{s}"] for s in singles)
    variants = {
        "matched": (d_ft_pt - pre_a_pt, d_ft - pre_a, pre_a_pt),
        "indep": (d_ft_pt - pre_b_pt, d_ft - pre_b, pre_b_pt),
        "indep_boot": (d_ft_pt - pre_b2_pt, d_ft - pre_b2, pre_b2_pt),
        "trunc": (d_ft_pt - max(0.0, pre_a_pt), d_ft - np.maximum(0.0, pre_a), pre_a_pt),
    }
    out: dict = {"n": int(len(y)), "n_neg": n_neg, "n_groups": int(len(np.unique(g))), "n_boot_valid": int(len(bt)),
                 "lens_steps": E, "r_star_ft": r_ft, "r_star_pre": r_pre,
                 "delta_ft": dstat(d_ft_pt, d_ft), "did": {}}  # fmt: skip
    for vname, (pv, dv, prev) in variants.items():
        out["did"][vname] = {"delta_pre": float(prev), "did": float(pv), "ci95": ci(dv),
                             "p_one_sided": float(np.mean(dv <= 0)), "verdict": verdict(d_ft, dv)}  # fmt: skip
    ref = e.get("dbest") or {}
    out["e0_check"] = {"delta_ft_abs_diff": abs(d_ft_pt - ref["d"]) if ref.get("d") is not None else None,
                       "did_matched_abs_diff": abs(variants["matched"][0] - ref["did"]) if ref.get("did") is not None else None,
                       "e0_best": e.get("best_name"), "r_star_matches_e0": r_ft == e.get("best_name"),
                       "e0_verdict": e.get("verdict")}  # fmt: skip
    out["pre_ft"] = {n: metric_block(y, rows[f"blind:{n}"], bt[:, ix[f"blind:{n}"]], n_neg)
                     for n in ["looptrace_full"] + singles}  # fmt: skip
    out["ft"] = {n: metric_block(y, rows[n], bt[:, ix[n]], n_neg) for n in ["looptrace_full"] + singles}
    if not extended:
        return out

    # ---------------- supervised reference baselines + unsupervised multi-step scores
    srefs = [f"sref_r{r}" for r in E]
    best_sref = max(srefs, key=pt.get)
    rs = int(r_ft.rsplit("_r", 1)[1])
    shown = (["looptrace_full", "all_steps", "ltref", best_sref, f"sref_r{rs}", "oracle_ref", f"oracle_ref_r{rs}",
              "oracle_mean", "bb_loss", "bb_minkpp20", "mean_minkpp20", "mean_negnll", "dnll_r1_rR"])  # fmt: skip
    R = {"best_sref": best_sref, "metrics": {n: metric_block(y, rows[n], bt[:, ix[n]], n_neg) for n in dict.fromkeys(shown)},
         "sref_auroc_by_step": {r: pt[f"sref_r{r}"] for r in E}, "comparisons": {}}  # fmt: skip
    for n in ("all_steps", "mean_minkpp20", "mean_negnll", "dnll_r1_rR", "bb_loss", "bb_minkpp20"):
        R["metrics"][n]["pre_ft_auroc"] = pt[f"blind:{n}"]

    def comp(a: str, b: str, did: bool = False) -> dict:
        d = dstat(pt[a] - pt[b], A(a) - A(b))
        if did:
            bd = A(f"blind:{a}") - A(f"blind:{b}")
            dd = (A(a) - A(b)) - bd
            d.update(blind_delta=pt[f"blind:{a}"] - pt[f"blind:{b}"], did=float(d["delta"] - (pt[f"blind:{a}"] - pt[f"blind:{b}"])),
                     did_ci95=ci(dd), did_p_one_sided=float(np.mean(dd <= 0)), verdict=verdict(A(a) - A(b), dd))  # fmt: skip
        else:
            d["verdict_ci_only"] = "ci_gt_0" if d["ci95"][0] > 0 else ("ci_lt_0" if d["ci95"][1] < 0 else "ns")
        return {"a": a, "b": b, **d}

    C_ = R["comparisons"]
    C_["looptrace__vs__best_single"] = comp("looptrace_full", r_ft, did=True)
    C_["all_steps__vs__best_single"] = comp("all_steps", r_ft, did=True)
    C_["looptrace__vs__all_steps"] = comp("looptrace_full", "all_steps", did=True)
    C_["ltref__vs__best_sref"] = comp("ltref", best_sref)  # information-set matched (both see the pre-FT model)
    C_["best_sref__vs__best_single"] = comp(best_sref, r_ft)  # value of the pre-FT reference for a single step
    C_["ltref__vs__looptrace"] = comp("ltref", "looptrace_full")
    C_["best_sref__vs__looptrace"] = comp(best_sref, "looptrace_full")
    C_["best_sref__vs__oracle_ref_rstar"] = comp(best_sref, f"oracle_ref_r{rs}")  # supervision gain at r*
    C_["oracle_mean__vs__oracle_ref"] = comp("oracle_mean", "oracle_ref")
    for a, b in (("mean_minkpp20", "bb_minkpp20"), ("mean_negnll", "bb_loss"), ("dnll_r1_rR", "bb_loss")):
        C_[f"{a}__vs__{b}"] = comp(a, b, did=True)
    R["note"] = ("sref/ltref/oracle use the pre-fine-tuning model as a reference (stronger threat model); their blind "
                 "is degenerate, so only CI-based verdicts are reported for them. best_sref is a post-hoc argmax.")
    out["reference"] = R
    return out


def run_did(args, runs, C, main, conds, eng, out_dir) -> dict:
    mk = main_keys(main)
    keys = sorted(mk) if args.scope == "main" else sorted(C)
    keys = [k for k in keys if C[k]["fam"] != "K2" and C[k]["variant"] != "legacy_r16"]
    if args.only:
        keys = [k for k in keys if re.search(args.only, k)]
    if args.max_conds:
        keys = keys[: args.max_conds]
    res, miss = {}, []
    for i, k in enumerate(keys, 1):
        c, e = conds.get(k), C[k]
        if c is None:
            miss.append(k)
            continue
        ext = k in mk and ref_scope(e)
        fp = hashlib.sha1(json.dumps([VERSION, k, ext, file_sig(c.ft_path), file_sig(c.base_path), eng.n_rep,
                                      eng.fold_seed, eng.n_boot, eng.boot_seed]).encode()).hexdigest()  # fmt: skip
        path = out_dir / "cache" / "did" / f"{safe(k)}.json"
        hit = load_cached(path, fp, args.force)
        if hit is None:
            t1 = time.time()
            try:
                hit = eval_condition(c, e, eng, extended=ext)
            except Exception as ex:  # noqa: BLE001
                warnings.warn(f"{k} failed: {type(ex).__name__}: {ex}")
                res[k] = {"error": f"{type(ex).__name__}: {ex}"}
                continue
            hit["meta"] = {kk: e[kk] for kk in ("dom", "model", "variant", "epoch", "seed", "src")}
            hit["main_cell"] = list(mk[k]) if k in mk else None
            save_cached(path, fp, hit)
            d = hit.get("did", {})
            print(f"[did {i}/{len(keys)}] {k}: dFT {hit['delta_ft']['delta']:+.4f} | DiD matched "
                  f"{d.get('matched', {}).get('did', float('nan')):+.4f} ({d.get('matched', {}).get('verdict')}) indep "
                  f"{d.get('indep', {}).get('did', float('nan')):+.4f} ({d.get('indep', {}).get('verdict')}) trunc "
                  f"{d.get('trunc', {}).get('did', float('nan')):+.4f} ({d.get('trunc', {}).get('verdict')}) | e0 diff "
                  f"{hit['e0_check']['did_matched_abs_diff']} [{time.time() - t1:.0f}s]", flush=True)  # fmt: skip
        res[k] = hit
    return {"conditions": res, "missing_features": miss, "aggregate": aggregate_did(res, C, main)}


def aggregate_did(res: dict, C: dict, main: dict) -> dict:
    ok = {k: v for k, v in res.items() if "did" in v}
    variants = ("matched", "indep", "indep_boot", "trunc")
    count = lambda ks: {v: {"robust": sum(ok[k]["did"][v]["verdict"] == "robust" for k in ks), "n": len(ks)}  # noqa: E731
                        for v in variants}  # fmt: skip
    cells = {}
    for cell, a in main.items():
        ks = [k for k in (a or {}).get("keys", []) if k in ok]
        if not ks:
            continue
        ent = {"keys": ks, "robust": count(ks),
               "did_mean": {v: float(np.mean([ok[k]["did"][v]["did"] for k in ks])) for v in variants},
               "pre_ft_looptrace_auroc_mean": float(np.mean([ok[k]["pre_ft"]["looptrace_full"]["auroc"]["point"] for k in ks])),
               "pre_ft_single_auroc_mean": {s: float(np.mean([ok[k]["pre_ft"][s]["auroc"]["point"] for k in ks]))
                                            for s in ok[ks[0]]["pre_ft"] if s.startswith("single_r")},
               "max_e0_did_abs_diff": max((ok[k]["e0_check"]["did_matched_abs_diff"] or 0.0) for k in ks)}  # fmt: skip
        ref = [ok[k]["reference"] for k in ks if "reference" in ok[k]]
        if ref:
            ent["reference"] = {cmp: {"delta_mean": float(np.mean([r["comparisons"][cmp]["delta"] for r in ref])),
                                      "n_ci_gt_0": sum(r["comparisons"][cmp]["ci95"][0] > 0 for r in ref),
                                      "n_robust": sum(r["comparisons"][cmp].get("verdict") == "robust" for r in ref),
                                      "n": len(ref)} for cmp in ref[0]["comparisons"]}  # fmt: skip
        cells["/".join(map(str, cell))] = ent
    by_group = defaultdict(list)
    for k in ok:
        e = C[k]
        by_group[("main" if ok[k].get("main_cell") else "appendix", "looped" if e["model"] in mat.LOOPED else "ff")].append(k)
    return {"main_cells": cells, "robust_counts": {"/".join(g): count(ks) for g, ks in sorted(by_group.items())},
            "robust_counts_all": count(list(ok)),
            "verdict_changes_vs_matched": {v: sorted(k for k in ok if ok[k]["did"][v]["verdict"] != ok[k]["did"]["matched"]["verdict"])
                                           for v in variants[1:]},
            "max_e0_did_abs_diff": max([ok[k]["e0_check"]["did_matched_abs_diff"] or 0.0 for k in ok], default=None),
            "n_r_star_mismatch_vs_e0": sum(not ok[k]["e0_check"]["r_star_matches_e0"] for k in ok)}  # fmt: skip


# ============================================================================================ part nested


def nested_task(Z, y, g, n_splits: int, fold_seed: int, Cs: Sequence[float], inner: int, lr_seed: int):
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    fit = lambda C, tr: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=lr_seed)).fit(Z[tr], y[tr])  # noqa: E731,E501
    with threadpool_limits(1):
        fixed = {C: np.full(len(y), np.nan) for C in Cs}
        nested, chosen = np.full(len(y), np.nan), []
        for k, (tr, te) in enumerate(rv.make_folds("sgkf", y, g, n_splits, fold_seed)):
            for C in Cs:
                fixed[C][te] = fit(C, tr).predict_proba(Z[te])[:, 1]
            try:
                ifolds = rv.make_folds("sgkf", y[tr], g[tr], inner, fold_seed + 7919 + k)
            except ValueError:
                ifolds = rv.make_folds("gkf", y[tr], g[tr], inner, 0)
            score = {}
            for C in Cs:
                o = np.full(len(tr), np.nan)
                for itr, ite in ifolds:
                    o[ite] = fit(C, tr[itr]).predict_proba(Z[tr[ite]])[:, 1]
                score[C] = rv.auroc(y[tr], o)
            cbest = max(Cs, key=lambda C: score[C])  # ties -> smallest C (strongest regularisation)
            chosen.append(cbest)
            nested[te] = fixed[cbest][te]  # refit on the full outer training fold with the selected C
    return fixed, nested, chosen


def eval_nested(c, eng: Engine, args) -> dict:
    ft, base = rv.load_pair(c)
    if base is None:
        return {"skipped": "no pre-fine-tuning features"}
    E = rv.lens_steps(ft.names)
    y, g = ft.y.astype(int), ft.groups
    sets_ft, sets_bl = build_sets(ft, base, E, extended=False)
    Cs = tuple(float(x) for x in args.c_grid.split(","))
    jobs = [(side, n, k) for side, sets in (("ft", sets_ft), ("blind", sets_bl)) for n in sets for k in range(args.nested_rep)]
    from joblib import delayed  # noqa: PLC0415

    fn = lambda side, n, k: (nested_task, ((sets_ft if side == "ft" else sets_bl)[n], y, g, c.n_folds,  # noqa: E731
                                           eng.fold_seed + k, Cs, args.inner_folds, c.seed))  # fmt: skip
    if eng.runner.par is None:
        outs = [f(*a) for f, a in (fn(*j) for j in jobs)]
    else:
        outs = eng.runner.par(delayed(f)(*a) for f, a in (fn(*j) for j in jobs))
    agg: Dict[Tuple[str, str], dict] = {}
    chosen: Dict[str, list] = defaultdict(list)
    for (side, n, k), (fixed, nested, ch) in zip(jobs, outs):
        a = agg.setdefault((side, n), {"nested": [], **{C: [] for C in Cs}})
        a["nested"].append(nested)
        for C in Cs:
            a[C].append(fixed[C])
        chosen[f"{side}:{n}"] += ch
    labels = ["nested"] + list(Cs)
    rows, names = [], []
    for (side, n), a in agg.items():
        for lab in labels:
            names.append((side, n, lab))
            rows.append(np.mean(a[lab], axis=0))
    S = np.stack(rows)
    bt = eng.boot(y, g, S, n_boot=args.nested_boot)
    ix = {t: i for i, t in enumerate(names)}
    pt = {t: rv.auroc(y, S[i]) for t, i in ix.items()}
    singles = [f"single_r{r}" for r in E]
    out: dict = {"n": int(len(y)), "C_grid": list(Cs), "nested_rep": args.nested_rep, "by_C": {},
                 "selected_C_freq": {k: {str(C): v.count(C) for C in Cs} for k, v in chosen.items()}}  # fmt: skip
    for lab in labels:
        r_ft = max(singles, key=lambda s: pt[("ft", s, lab)])
        A = lambda side, n: bt[:, ix[(side, n, lab)], 0]  # noqa: E731
        d_ft = A("ft", "looptrace_full") - A("ft", r_ft)
        pre = A("blind", "looptrace_full") - A("blind", r_ft)
        d_pt = pt[("ft", "looptrace_full", lab)] - pt[("ft", r_ft, lab)]
        pre_pt = pt[("blind", "looptrace_full", lab)] - pt[("blind", r_ft, lab)]
        out["by_C"][str(lab)] = {"looptrace_auroc": pt[("ft", "looptrace_full", lab)], "best_single": r_ft,
                                 "best_single_auroc": pt[("ft", r_ft, lab)], "delta_best": dstat(d_pt, d_ft),
                                 "did_matched": {"did": d_pt - pre_pt, "ci95": ci(d_ft - pre),
                                                 "p_one_sided": float(np.mean((d_ft - pre) <= 0))},
                                 "verdict": verdict(d_ft, d_ft - pre)}  # fmt: skip
    return out


def run_nested(args, C, main, conds, eng, out_dir) -> dict:
    keys = sorted(main_keys(main))
    if args.only:
        keys = [k for k in keys if re.search(args.only, k)]
    if args.max_conds:
        keys = keys[: args.max_conds]
    res = {}
    for i, k in enumerate(keys, 1):
        c = conds.get(k)
        if c is None:
            continue
        fp = hashlib.sha1(json.dumps([VERSION, k, file_sig(c.ft_path), file_sig(c.base_path), args.c_grid, args.nested_rep,
                                      args.inner_folds, args.nested_boot, eng.fold_seed]).encode()).hexdigest()  # fmt: skip
        path = out_dir / "cache" / "nested" / f"{safe(k)}.json"
        hit = load_cached(path, fp, args.force)
        if hit is None:
            t1 = time.time()
            try:
                hit = eval_nested(c, eng, args)
            except Exception as ex:  # noqa: BLE001
                warnings.warn(f"nested {k} failed: {type(ex).__name__}: {ex}")
                res[k] = {"error": str(ex)}
                continue
            hit["meta"] = {kk: C[k][kk] for kk in ("dom", "model", "variant", "epoch", "seed")}
            save_cached(path, fp, hit)
            bc = hit.get("by_C", {})
            print(f"[nested {i}/{len(keys)}] {k}: " + " ".join(f"C={lab}:{v['delta_best']['delta']:+.3f}/{v['verdict'][:3]}"
                                                                for lab, v in bc.items()) + f" [{time.time() - t1:.0f}s]",
                  flush=True)  # fmt: skip
        res[k] = hit
    ok = {k: v for k, v in res.items() if "by_C" in v}
    labs = list(next(iter(ok.values()))["by_C"]) if ok else []
    agg = {lab: {"robust": sum(v["by_C"][lab]["verdict"] == "robust" for v in ok.values()), "n": len(ok),
                 "delta_best_mean": float(np.mean([v["by_C"][lab]["delta_best"]["delta"] for v in ok.values()]))}
           for lab in labs}  # fmt: skip
    stable = sum(len({v["by_C"][lab]["verdict"] for lab in labs}) == 1 for v in ok.values())
    return {"conditions": res, "aggregate": {"by_C": agg, "n_verdict_identical_across_all_C": stable, "n": len(ok)}}


# ============================================================================================ part weights


def lt_block(name: str) -> str:
    if re.match(r"^(nll|nll_tail|ent|ent_tail|hnorm)_r\d+_|^minkp*\d+_r\d+$", name):
        return "single_r" + re.search(r"_r(\d+)", name).group(1)
    if re.match(r"^(exp_exit|gate_ent|tau\d|pdf_)", name):
        return "exit"
    return "dynamics"


def run_weights(args, C, main, conds) -> dict:
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    res = {}
    for k in sorted(main_keys(main)):
        c = conds.get(k)
        if c is None or (args.only and not re.search(args.only, k)):
            continue
        ft, _ = rv.load_pair(c)
        E = rv.lens_steps(ft.names)
        names = list(ft.names)
        cols = rv.p1m().family_columns(names, E)["full"]
        lt_names = [names[i] for i in cols]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c.lr_c, max_iter=5000, random_state=c.seed))
        clf.fit(ft.X[:, cols].astype(np.float64), ft.y.astype(int))
        w = clf[-1].coef_[0]
        aw = np.abs(w)
        tot = float(aw.sum()) or 1.0
        blocks = defaultdict(float)
        for n, a in zip(lt_names, aw):
            b = lt_block(n)
            blocks["single_r1" if b == f"single_r{E[0]}" else ("single_rR" if b == f"single_r{E[-1]}" else b)] += a / tot
        idx = {n: i for i, n in enumerate(lt_names)}
        pairs, opp = 0.0, 0.0
        for n in lt_names:
            m = re.match(rf"^(.*)_r{E[0]}(_.*)?$", n)
            if not m:
                continue
            twin = f"{m.group(1)}_r{E[-1]}{m.group(2) or ''}"
            if twin in idx:
                a, b = w[idx[n]], w[idx[twin]]
                pairs += abs(a) + abs(b)
                if a * b < 0:
                    opp += abs(a) + abs(b)
        top = np.argsort(-aw)[: args.top_k]
        res[k] = {"meta": {kk: C[k][kk] for kk in ("dom", "model", "variant", "epoch", "seed")}, "n_features": len(lt_names),
                  "train_auroc": rv.auroc(ft.y.astype(int), clf.predict_proba(ft.X[:, cols].astype(np.float64))[:, 1]),
                  "block_abs_mass": dict(blocks), "r1_rR_pair_mass": pairs / tot,
                  "r1_rR_opposite_sign_share_of_pair_mass": opp / pairs if pairs else None,
                  "top": [{"name": lt_names[i], "coef_std": float(w[i]), "block": lt_block(lt_names[i])} for i in top]}  # fmt: skip
    cells = defaultdict(list)
    for k, v in res.items():
        m = v["meta"]
        cells[f"{m['dom']}/{m['model']}/{m['epoch']}"].append(v)
    agg = {}
    for cell, vs in cells.items():
        bl = sorted({b for v in vs for b in v["block_abs_mass"]})
        topc = defaultdict(int)
        for v in vs:
            for t in v["top"][:10]:
                topc[t["name"]] += 1
        agg[cell] = {"n_seeds": len(vs), "block_abs_mass_mean": {b: float(np.mean([v["block_abs_mass"].get(b, 0.0) for v in vs])) for b in bl},
                     "opposite_sign_share_mean": float(np.mean([v["r1_rR_opposite_sign_share_of_pair_mass"] or 0 for v in vs])),
                     "top10_recurrent": sorted(topc.items(), key=lambda t: -t[1])[:15]}  # fmt: skip
    return {"note": "standardized LR (E0 C) fit on all items of the condition; |coef| mass is a descriptive weight share, "
                    "not a causal attribution. 'opposite sign' = r1 / rR twins of the same statistic with opposite "
                    "coefficients (the classifier contrasts shallow vs deep readouts = self-reference).",
            "conditions": res, "cells": agg}  # fmt: skip


# ============================================================================================ part json


def run_json(C, reps, main) -> dict:
    tpr = {}
    for k, e in C.items():
        rep = reps[k]
        if rep.get("min_resolvable_fpr", 1) > 0.01 + 1e-12:
            continue
        al = rep.get("aliases", {})
        row = {"n_neg": rep["n_neg"], "min_resolvable_fpr": rep["min_resolvable_fpr"], "dom": e["dom"], "model": e["model"],
               "variant": e["variant"], "epoch": e["epoch"], "seed": e["seed"]}  # fmt: skip
        for n in ("looptrace_full", "best_single_any", "single_rR", "bb_loss", "bb_minkpp20", "oracle_ref", "permuted_dim"):
            kk = al.get(n, n)
            v = rv.g(rep, "metrics", kk, "tpr_at_1pct_fpr")
            if v is not None:
                row[n] = {"name": kk, **v}
        tpr[k] = row
    tpr_cells = {}
    for cell, a in main.items():
        ks = [k for k in (a or {}).get("keys", []) if k in tpr]
        if ks:
            tpr_cells["/".join(map(str, cell))] = {
                n: {"mean": float(np.mean([tpr[k][n]["point"] for k in ks if n in tpr[k]])),
                    "per_seed": {C[k]["seed"]: [tpr[k][n]["point"], tpr[k][n]["ci95"]] for k in ks if n in tpr[k]}}
                for n in ("looptrace_full", "best_single_any", "bb_loss", "bb_minkpp20", "oracle_ref") if n in tpr[ks[0]]}  # fmt: skip
    ref = {}
    for cell, a in main.items():
        if not a:
            continue
        rows = []
        for k in a["keys"]:
            rep = reps[k]
            rstar = mat.step_of(rep["aliases"]["best_single_any"])
            rows.append({"seed": C[k]["seed"], "r_star": rstar,
                         "oracle_ref_R": rv.g(rep, "metrics", "oracle_ref", "auroc"),
                         "oracle_ref_rstar": rv.g(rep, "metrics", f"oracle_ref_r{rstar}", "auroc"),
                         "oracle_ref_by_step": {r: rv.g(rep, "metrics", f"oracle_ref_r{r}", "auroc", "point") for r in rep["lens_steps"]}})  # fmt: skip
        modal = a["step"]
        ent = {"modal_r_star": modal, "per_seed": rows,
               "oracle_ref_R_mean": mat.mean([rv.g(r, "oracle_ref_R", "point") for r in rows]),
               "oracle_ref_at_modal_rstar_mean": mat.mean([r["oracle_ref_by_step"].get(modal) for r in rows]),
               "oracle_ref_best_step_mean": mat.mean([max((v for v in r["oracle_ref_by_step"].values() if v is not None), default=None)
                                                      for r in rows])}  # fmt: skip
        ref["/".join(map(str, cell))] = ent
    hug = {c: v for c, v in ref.items() if "/huginn/" in c}
    return {"tpr_at_1pct": {"n_conditions": len(tpr), "conditions": tpr, "main_cells": tpr_cells},
            "ref_dagger": {"cells": ref, "huginn": hug,
                           "note": "zero-label Ref.(dagger) = -(NLL_FT(r) - NLL_preFT(r)); E0 summary values (no recompute). "
                                   "Huginn's paper column used r=R=32; the r* (modal best supervised step, 8) value is "
                                   "oracle_ref_at_modal_rstar_mean."}}  # fmt: skip


# ============================================================================================ part rq2


def rq2_pairs(runs: Path) -> Tuple[List[dict], Dict[tuple, Path]]:
    gold, runs_ = {}, []
    for d in sorted(runs.iterdir()):
        m = RQ2_DIR_RX.match(d.name)
        if not m or "smoke" in d.name or not (d / "unlearning_results.json").exists():
            continue
        _, split, model, tag, seed = m.groups()
        if tag == "retrain_gold":
            gold[(split, model, int(seed))] = d
        else:
            runs_.append({"dir": d, "split": split, "model": model, "tag": tag, "seed": int(seed)})
    for r in runs_:
        r["retrain"] = gold.get((r["split"], r["model"], r["seed"]))
    return runs_, gold


def paired_draws(A: Dict[int, Tuple[np.ndarray, np.ndarray]], B, g_pos, g_neg, n_boot: int, seed: int):
    """phase4_unlearning_retrain_eval.paired_delta (same stratified author draws), returning the draws as well."""
    gp, gn = rv.group_members(g_pos), rv.group_members(g_neg)
    rng = np.random.default_rng(seed)
    dp, dn = rng.integers(0, len(gp), (n_boot, len(gp))), rng.integers(0, len(gn), (n_boot, len(gn)))
    idx = [(np.concatenate([gp[k] for k in a]), np.concatenate([gn[k] for k in b])) for a, b in zip(dp, dn)]
    pts, draws = {}, {}
    for r in sorted(A):
        (ap, an), (bp, bn) = A[r], B[r]
        pts[r] = float((ap.mean() - an.mean()) - (bp.mean() - bn.mean()))
        draws[r] = np.array([(ap[i].mean() - an[j].mean()) - (bp[i].mean() - bn[j].mean()) for i, j in idx])
    return pts, draws


def answer_delta_ret(ud: Path, td: Path, m: str, E: List[int], n_boot: int, seed: int, margins: Sequence[float]):
    pu, pt = ud / f"answer_nll_{m}.npz", td / "answer_nll_retrain_gold.npz"
    if not (pu.exists() and pt.exists()):
        return {"missing": [str(p) for p in (pu, pt) if not p.exists()]}
    zu, zt = np.load(pu), np.load(pt)
    A, B, grp = {}, {}, {}
    for s in ("forget_heldout", "holdout_heldout"):
        iu, it = zu[f"{s}__ids"].astype(str), zt[f"{s}__ids"].astype(str)
        if set(iu) != set(it):
            raise AssertionError(f"answer_nll item ids differ ({s})")
        pos = {k: i for i, k in enumerate(it)}
        perm = np.array([pos[k] for k in iu])
        grp[s] = zu[f"{s}__groups"]
        for r in E:
            A.setdefault(r, {})[s] = zu[f"{s}__r{r}"].astype(np.float64)
            B.setdefault(r, {})[s] = zt[f"{s}__r{r}"].astype(np.float64)[perm]
    A2 = {r: (A[r]["forget_heldout"], A[r]["holdout_heldout"]) for r in E}
    B2 = {r: (B[r]["forget_heldout"], B[r]["holdout_heldout"]) for r in E}
    pts, dr = paired_draws(A2, B2, grp["forget_heldout"], grp["holdout_heldout"], n_boot, seed)
    out = {"by_step": {}, "tost_rR": {}}
    for r in E:
        lo, hi = ci(dr[r])
        out["by_step"][str(r)] = {"delta_ret": pts[r], "ci95": [lo, hi], "ci95_width": hi - lo,
                                  "ci90": np.percentile(dr[r], [5, 95]).tolist()}  # fmt: skip
    R = E[-1]
    for mg in margins:
        lo90, hi90 = np.percentile(dr[R], [5, 95])
        out["tost_rR"][f"{mg:g}"] = {"margin": mg, "ci90": [float(lo90), float(hi90)],
                                     "equivalent": bool(-mg < lo90 and hi90 < mg),
                                     "p_tost_boot": float(max(np.mean(dr[R] >= mg), np.mean(dr[R] <= -mg)))}  # fmt: skip
    return out


def run_rq2(args, runs: Path, eng: Engine, out_dir: Path) -> dict:
    Feats = rv.p1m().Feats
    items, _ = rq2_pairs(runs)
    subsets = [s.strip() for s in args.rq2_subsets.split(",") if s.strip()]
    methods = [m.strip() for m in args.rq2_methods.split(",") if m.strip()]
    margins = [float(x) for x in args.tost_margins.split(",")]
    res, skipped = {}, []
    for it in items:
        ud, td = it["dir"], it["retrain"]
        if td is None:
            skipped.append(f"{ud.name}: no same-seed retrain_gold")
            continue
        U, T = json.loads((ud / "unlearning_results.json").read_text()), json.loads((td / "unlearning_results.json").read_text())
        E = [int(r) for r in U["lens_steps"]]
        fit_qas = int(rv.g(U, "args", "fit_qas", default=12))
        lr_seed, C_, nf = int(rv.g(U, "args", "seed", default=0)), float(rv.g(U, "args", "lr_c", default=0.3)), int(rv.g(U, "args", "n_folds", default=5))
        Fr = Feats.load(td / "features_retrain_gold.npz")
        ids = Fr.item_ids.astype(str)
        off = rv.tofu_qa_offset(ids)
        sel_of = {"heldout": off >= fit_qas, "all": np.ones(len(ids), bool), "fit": off < fit_qas}
        Tm = T["methods"]["retrain_gold"]
        for m in methods:
            if m not in U.get("methods", {}) or not (ud / f"features_{m}.npz").exists():
                continue
            key = f"{ud.name}/{m}"
            fp = hashlib.sha1(json.dumps([VERSION, key, file_sig(ud / f"features_{m}.npz"), file_sig(td / "features_retrain_gold.npz"),
                                          subsets, margins, eng.n_rep, eng.n_boot]).encode()).hexdigest()  # fmt: skip
            path = out_dir / "cache" / "rq2" / f"{safe(key)}.json"
            hit = load_cached(path, fp, args.force)
            if hit is not None:
                res[key] = hit
                continue
            t1 = time.time()
            import phase4_unlearning_retrain_eval as ure  # noqa: PLC0415  (read-only)

            Fm = ure.align(Feats.load(ud / f"features_{m}.npz"), ids)
            if list(Fm.names) != list(Fr.names) or not np.array_equal(Fm.y, Fr.y):
                raise AssertionError(f"{key}: features not aligned with retrain_gold")
            Mu = U["methods"][m]
            ent = {"split": it["split"], "model": it["model"], "seed": it["seed"], "tag": it["tag"], "method": m,
                   "readout": rv.g(U, "args", "unlearn_readout"), "unlearn_lr": rv.g(U, "args", "unlearn_lr"),
                   "max_retain_degrade": rv.g(U, "args", "max_retain_degrade"), "retrain_dir": td.name,
                   "utility": {k: Mu.get(k) for k in UTIL_KEYS}, "retrain_utility": {k: Tm.get(k) for k in UTIL_KEYS},
                   "utility_minus_retrain": {k: (Mu[k] - Tm[k]) if Mu.get(k) is not None and Tm.get(k) is not None else None
                                             for k in UTIL_KEYS},
                   "train": {k: (Mu.get("train") or {}).get(k) for k in ("opt_steps", "stopped_early", "rolled_back", "best_step",
                                                                        "guard0", "guard_limit", "final_guard_nll")},
                   "answer_delta_ret": answer_delta_ret(ud, td, m, E, eng.n_boot, lr_seed, margins), "mia_vs_retrain": {}}  # fmt: skip
            for s in subsets:
                sel = sel_of[s]
                Fa, Fb = ure.sub(Fm, sel), ure.sub(Fr, sel)
                y, g = Fa.y.astype(int), Fa.groups
                setsA, setsB = build_sets(Fa, Fb, E, extended=False)  # (unlearned sets, retrain_gold sets)
                kw = dict(C=C_, n_splits=nf, lr_seed=lr_seed)
                oa = eng.oof(f"RQ2/{ud.name}/{m}/{s}", setsA, y, g, sig=arr_hash(Fa.item_ids) + json.dumps(file_sig(ud / f"features_{m}.npz")), **kw)
                ob = eng.oof(f"RQ2/{td.name}/retrain_gold/{s}", setsB, y, g, sig=arr_hash(Fb.item_ids) + json.dumps(file_sig(td / "features_retrain_gold.npz")), **kw)  # fmt: skip
                za, zb = zero_label(Fa, E), zero_label(Fb, E)
                names = [f"single_r{r}" for r in E] + ["looptrace_full", "bb_loss"] + [f"neg_nll_r{r}" for r in E]
                rows = [oa.get(n, za.get(n)) for n in names] + [ob.get(n, zb.get(n)) for n in names]
                bt = eng.boot(y, g, np.stack(rows))
                k_ = len(names)
                st: dict = {"n": int(len(y)), "n_groups": int(len(np.unique(g))), "by_score": {}}
                for i, n in enumerate(names):
                    pa, pb = rv.auroc(y, rows[i]), rv.auroc(y, rows[k_ + i])
                    st["by_score"][n] = {"auroc_unlearn": pa, "auroc_unlearn_ci95": ci(bt[:, i, 0]), "auroc_retrain": pb,
                                         "auroc_retrain_ci95": ci(bt[:, k_ + i, 0]),
                                         "delta_auroc": dstat(pa - pb, bt[:, i, 0] - bt[:, k_ + i, 0])}  # fmt: skip
                ent["mia_vs_retrain"][s] = st
            save_cached(path, fp, ent)
            res[key] = ent
            h = ent["mia_vs_retrain"].get(subsets[0], {}).get("by_score", {})
            print(f"[rq2] {key}: dAUROC LT {h.get('looptrace_full', {}).get('delta_auroc', {}).get('delta', float('nan')):+.3f} "
                  f"r1 {h.get(f'single_r{E[0]}', {}).get('delta_auroc', {}).get('delta', float('nan')):+.3f} | retain NLL-retrain "
                  f"{ent['utility_minus_retrain']['retain_eval_nll'] or float('nan'):+.3f} [{time.time() - t1:.0f}s]", flush=True)  # fmt: skip
    return {"runs": res, "skipped": skipped, "aggregate": aggregate_rq2(res, subsets[0], margins)}


def aggregate_rq2(res: dict, s0: str, margins) -> dict:
    groups = defaultdict(list)
    for k, v in res.items():
        groups[f"{v['model']}/{v['split']}/{v['tag']}/{v['method']}"].append(v)
    out = {}
    for gk, vs in sorted(groups.items()):
        ent: dict = {"n_seeds": len(vs), "seeds": sorted(v["seed"] for v in vs), "delta_auroc": {}, "delta_ret": {}, "utility": {}}
        names = list(vs[0]["mia_vs_retrain"].get(s0, {}).get("by_score", {}))
        for n in names:
            ds = [v["mia_vs_retrain"][s0]["by_score"][n]["delta_auroc"] for v in vs]
            ent["delta_auroc"][n] = {"mean": float(np.mean([d["delta"] for d in ds])),
                                     "n_ci_gt_0": sum(d["ci95"][0] > 0 for d in ds), "n_ci_lt_0": sum(d["ci95"][1] < 0 for d in ds)}  # fmt: skip
        steps = list((vs[0]["answer_delta_ret"].get("by_step") or {}))
        for r in steps:
            ds = [v["answer_delta_ret"]["by_step"][r] for v in vs if "by_step" in v["answer_delta_ret"]]
            ent["delta_ret"][r] = {"mean": float(np.mean([d["delta_ret"] for d in ds])),
                                   "ci95_width_mean": float(np.mean([d["ci95_width"] for d in ds])),
                                   "n_ci_excl_0": sum(d["ci95"][0] > 0 or d["ci95"][1] < 0 for d in ds)}  # fmt: skip
        for mg in margins:
            tt = [v["answer_delta_ret"]["tost_rR"][f"{mg:g}"] for v in vs if "tost_rR" in v["answer_delta_ret"]]
            ent[f"tost_rR_equivalent_{mg:g}"] = f"{sum(t['equivalent'] for t in tt)}/{len(tt)}"
        for k in UTIL_KEYS:
            xs = [v["utility"][k] for v in vs if v["utility"].get(k) is not None]
            ds = [v["utility_minus_retrain"][k] for v in vs if v["utility_minus_retrain"].get(k) is not None]
            ent["utility"][k] = {"mean": mat.mean(xs), "minus_retrain_mean": mat.mean(ds), "minus_retrain_max": max(ds) if ds else None}
        ent["n_retain_nll_within_0.10_of_retrain"] = sum((v["utility_minus_retrain"]["retain_eval_nll"] or 9) <= 0.10 for v in vs)
        out[gk] = ent
    return out


# ============================================================================================ list / main


def do_list(args, runs: Path) -> None:
    chk = {n: (runs / p).exists() for n, p in mat.SOURCES.items() if n in ("P3", "P4")}
    print(f"[list] E0 summaries: {chk}")
    C, main, conds, reps, eargs = load_registry(runs)
    mk = main_keys(main)
    allk = [k for k in C if C[k]["fam"] != "K2" and C[k]["variant"] != "legacy_r16"]
    found = [k for k in allk if k in conds]
    with_base = [k for k in found if conds[k].base_path is not None and conds[k].base_path.exists()]
    ftok = [k for k in found if conds[k].ft_path.exists()]
    print(f"[list] registry: {len(C)} conditions (P3+P4); did scope=all: {len(allk)} | discovered {len(found)} | "
          f"FT npz present {len(ftok)} | pre-FT npz present {len(with_base)}")
    print(f"[list] main cells {sum(1 for a in main.values() if a)} -> {len(mk)} main conditions "
          f"({sum(k in conds for k in mk)} discovered; {sum(ref_scope(C[k]) for k in mk)} in the reference scope)")
    miss = sorted(set(allk) - set(found))
    if miss:
        print(f"[list] NOT discovered ({len(miss)}): {miss[:10]}{' ...' if len(miss) > 10 else ''}")
    print(f"[list] E0 args P3 {eargs['P3'].get('n_rep')}/{eargs['P3'].get('fold_seed')}/{eargs['P3'].get('n_boot')} "
          f"P4 {eargs['P4'].get('n_rep')}/{eargs['P4'].get('fold_seed')}/{eargs['P4'].get('n_boot')} (n_rep/fold_seed/n_boot)")
    items, gold = rq2_pairs(runs)
    print(f"[list] rq2: {len(items)} unlearning runs, {len(gold)} retrain_gold runs")
    for it in items:
        ud = it["dir"]
        meths = [m for m in RQ2_METHODS if (ud / f"features_{m}.npz").exists()]
        anl = [m for m in meths if (ud / f"answer_nll_{m}.npz").exists()]
        print(f"   {ud.name:58s} retrain={it['retrain'].name if it['retrain'] else 'MISSING'} feats={len(meths)} "
              f"answer_nll={len(anl)} [{','.join(meths)}]")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--out-dir", default=None, help="default <runs>/phase5_cpu_audits")
    p.add_argument("--parts", default=",".join(PARTS))
    p.add_argument("--scope", default="all", choices=("main", "all"), help="conditions of part did")
    p.add_argument("--only", default=None, help="regex on condition keys (did / nested / weights)")
    p.add_argument("--max-conds", type=int, default=0, help="smoke: first N conditions per part")
    p.add_argument("--n-rep", type=int, default=10)
    p.add_argument("--fold-seed", type=int, default=1000)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--c-grid", default=",".join(map(str, C_GRID)))
    p.add_argument("--nested-rep", type=int, default=3)
    p.add_argument("--inner-folds", type=int, default=4)
    p.add_argument("--nested-boot", type=int, default=1000)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--rq2-subsets", default="heldout,all")
    p.add_argument("--rq2-methods", default=",".join(RQ2_METHODS))
    p.add_argument("--tost-margins", default="0.10,0.15")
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
    if args.list:
        do_list(args, runs)
        return
    out_dir = Path(args.out_dir) if args.out_dir else runs / "phase5_cpu_audits"
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    bad = [p for p in parts if p not in PARTS]
    if bad:
        raise SystemExit(f"unknown parts {bad}")
    n_jobs = args.n_jobs if args.n_jobs is not None else max(1, min(32, (os.cpu_count() or 2) - 1))
    need_reg = any(p in parts for p in ("did", "nested", "weights", "json"))
    C = main = conds = reps = eargs = None
    if need_reg:
        C, main, conds, reps, eargs = load_registry(runs)
        for src, a in eargs.items():
            if (a.get("n_rep"), a.get("fold_seed"), a.get("n_boot"), a.get("boot_seed")) != (args.n_rep, args.fold_seed, args.n_boot, args.boot_seed):
                warnings.warn(f"E0 {src} used n_rep/fold_seed/n_boot/boot_seed {a.get('n_rep')}/{a.get('fold_seed')}/"
                              f"{a.get('n_boot')}/{a.get('boot_seed')}; the matched DiD will not reproduce E0 exactly")  # fmt: skip
    ctx = nullcontext(None)
    if n_jobs > 1:
        from joblib import Parallel  # noqa: PLC0415

        ctx = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")
    outputs = {}
    with ctx as par:
        eng = Engine(rv.Runner(par), out_dir / "cache", n_rep=args.n_rep, fold_seed=args.fold_seed, n_boot=args.n_boot,
                     boot_seed=args.boot_seed, force=args.force)  # fmt: skip
        for part in parts:
            t1 = time.time()
            print(f"[p5-cpu] part {part}", flush=True)
            if part == "did":
                res, fname = run_did(args, runs, C, main, conds, eng, out_dir), "did_ref.json"
            elif part == "nested":
                res, fname = run_nested(args, C, main, conds, eng, out_dir), "nested_c.json"
            elif part == "weights":
                res, fname = run_weights(args, C, main, conds), "weights.json"
            elif part == "json":
                res, fname = run_json(C, reps, main), "json_tables.json"
            else:
                res, fname = run_rq2(args, runs, eng, out_dir), "rq2_unlearning.json"
            res["meta"] = {"version": VERSION, "runtime_s": round(time.time() - t1, 1), "args": vars(args)}
            rv.dump(res, out_dir / fname)
            outputs[part] = res
            print(f"[p5-cpu] part {part} done in {time.time() - t1:.0f}s -> {out_dir / fname}", flush=True)

    # summary.json merges the compact aggregates of every part present on disk (parts may run in separate invocations)
    summary = {"meta": {"version": VERSION, "runs_dir": str(runs), "runtime_s": round(time.time() - t0, 1),
                        "protocol": "E0 estimator (SGKF x n_rep, OOF averaged, C from the run config) and E0 cluster "
                                    "bootstrap draws; verdict = CI(Delta_FT) > 0 & DiD one-sided p < .05 & DiD CI > 0"}}  # fmt: skip
    for part, fname, keys in (("did", "did_ref.json", ("aggregate", "missing_features")),
                              ("nested", "nested_c.json", ("aggregate",)), ("weights", "weights.json", ("cells", "note")),
                              ("json", "json_tables.json", None), ("rq2", "rq2_unlearning.json", ("aggregate", "skipped"))):  # fmt: skip
        js = outputs.get(part)
        if js is None and (out_dir / fname).exists():
            js = json.loads((out_dir / fname).read_text())
        if js is None:
            continue
        if part == "json":
            summary[part] = {"tpr_at_1pct_main_cells": js["tpr_at_1pct"]["main_cells"],
                             "tpr_at_1pct_n_conditions": js["tpr_at_1pct"]["n_conditions"], "ref_dagger": js["ref_dagger"]}
        else:
            summary[part] = {k: js.get(k) for k in keys}
    rv.dump(summary, out_dir / "summary.json")
    print(f"[p5-cpu] done in {time.time() - t0:.0f}s -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
