#!/usr/bin/env python3
"""Phase 4 CPU Supplemental Audits (zero GPU, read-only over Phase 1-4 caches).

Produces <runs>/phase4_supplemental_audits/supplemental_audits.json containing:
  1. Standard Zlib zero-label MIA baseline (-NLL_R / zlib_bytes) with 2000-draw
     entity-cluster bootstrap 95% CIs across TOFU-Auth (K1), Enron (K3), and ECHR.
  2. Retrain-Gold 3 verification checks:
     (a) strict disjointness assertions (holdout & forget excluded from train_authors),
     (b) author-cluster group-label permutation test on retrain_self (heldout QAs),
     (c) Stage-0 training loss comparison across seeds s0/s1/s2.
  3. Huginn K1 r<=16 subset rescoring: drop r=32 features from phase4_k1_huginn-0125_r32_s{0,1,2}
     and re-run exact E0 (SGKF x 10, 2000 cluster bootstrap, pre-FT DiD) for apples-to-apples
     comparison against Phase 1 r<=16.
  4. Enron Core-Only I_matched = Delta_best(core) - Delta_best(full) paired
     sender-cluster bootstrap 95% CIs & one-sided p-values.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from joblib import Parallel, delayed

import phase1_mia_k123 as p1m  # noqa: E402
import phase3_reeval_mia_cv as rv  # noqa: E402
from loop_privacy.config import RUNS_DIR  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Standard Zlib zero-label baseline across TOFU-Auth, Enron, ECHR
# ---------------------------------------------------------------------------

def build_text_maps(runs_dir: Path) -> Dict[str, Dict[str, str]]:
    """Map item_id -> exact prompt text for K1 (TOFU-Auth), K3 (Enron), ECHR."""
    out: Dict[str, Dict[str, str]] = {}

    ns_k1 = argparse.Namespace(mode="k1_calibration", qas_per_author=4, k3_members=1000, k3_nonmembers=10000)
    _, ev_k1 = p1m.build_data(ns_k1)
    out["K1"] = {it.item_id: it.prompt for it in ev_k1}

    ns_k3 = argparse.Namespace(mode="k3_enron10k", qas_per_author=4, k3_members=1000, k3_nonmembers=10000)
    _, ev_k3 = p1m.build_data(ns_k3)
    out["ENRON"] = {it.item_id: it.prompt for it in ev_k3}

    echr_path = runs_dir / "phase4_echr_split" / "ecthr_a_seed42_m1000_n6000_tok60-256_ouro-1.4b.json"
    if echr_path.exists():
        ed = json.loads(echr_path.read_text())
        m = {}
        for row in ed["members"] + ed["nonmembers"]:
            m[str(row["case_id"])] = row["text"]
        out["ECHR"] = m
    return out


def zlib_score_from_feats(F: p1m.Feats, text_map: Dict[str, str], R: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (-nll_R, -nll_R / zlib_bytes) aligned to F.item_ids."""
    col = f"nll_r{R}_mean"
    if col not in F.names:
        raise KeyError(f"{col} not in {F.names[:10]}")
    nll = F.X[:, F.names.index(col)].astype(np.float64)
    zbytes = np.array([len(zlib.compress(text_map[str(i)].encode("utf-8"))) for i in F.item_ids], dtype=np.float64)
    # Standard Carlini/MIMIR Zlib ratio: loss / zlib_entropy (lower = member -> negate for AUROC)
    return -nll, -(nll / np.maximum(zbytes, 1.0))


def boot_single_metrics(y: np.ndarray, s: np.ndarray, groups: np.ndarray, runner: rv.Runner, n_boot: int = 2000, seed: int = 0) -> dict:
    members = rv.group_members(groups)
    n_g = len(members)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_g, size=(n_boot, n_g))
    S = s[None, :]
    pt = rv.fast_metrics(y, s)
    arr = runner.boot(y, S, members, draws)[:, 0, :]
    valid = ~np.isnan(arr[:, 0])
    arr = arr[valid]
    res = {}
    for idx, name in enumerate(rv.METRICS):
        vals = arr[:, idx]
        res[name] = {
            "point": float(pt[idx]),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        }
    return res


def run_zlib_baselines(runs_dir: Path, text_maps: Dict[str, Dict[str, str]], n_jobs: int = 16) -> dict:
    targets: List[Tuple[str, str, Path, Path]] = []

    def add_run(domain: str, label: str, rdir: Path, tag: str, epochs: List[int]) -> None:
        if not rdir.exists():
            return
        bases = sorted(rdir.glob("features_base_*.npz"))
        if not bases:
            return
        base_p = bases[0]
        for ep in epochs:
            fp = rdir / f"features_ft_{tag}_ep{ep}.npz"
            if fp.exists():
                targets.append((domain, f"{label}/ep{ep}", fp, base_p))

    # K1 (TOFU-Auth) 3 seeds + FF controls
    for m, eps in [
        ("ouro-1.4b", [1, 2, 3]), ("ouro-2.6b", [1, 2, 3]),
        ("parcae-1.3b", [1, 2, 3]), ("benice-1.3b", [1, 2, 3]),
    ]:
        add_run("K1", f"k1/{m}_s0", runs_dir / f"phase1_k1_{m}", "native", eps)
        for s in [1, 2]:
            add_run("K1", f"k1/{m}_s{s}", runs_dir / f"phase4_k1_{m}_s{s}", "native", eps)
    for s in [0, 1, 2]:
        add_run("K1", f"k1/huginn-0125_r32_s{s}", runs_dir / f"phase4_k1_huginn-0125_r32_s{s}", "native", [1, 2])
        add_run("K1", f"k1/smollm2-1.7b_k4_s{s}", runs_dir / f"phase4_ff_k1_smollm2-1.7b_k4_s{s}", "native", [1, 2, 3])
    add_run("K1", "k1/olmo2-1b_k4_s0", runs_dir / "phase4_ff_k1_olmo2-1b_k4_s0", "native", [1, 2, 3])

    # Enron (K3) 3 seeds + FF controls + FFT lr=1e-5
    for m in ["ouro-1.4b", "ouro-2.6b", "parcae-1.3b"]:
        add_run("ENRON", f"enron/{m}_s0", runs_dir / f"phase3_k3_enron10k_{m}", "native", [3, 5])
        for s in [1, 2]:
            add_run("ENRON", f"enron/{m}_s{s}", runs_dir / f"phase4_k3_enron10k_{m}_s{s}", "native", [3, 5])
    for s in [0, 1, 2]:
        add_run("ENRON", f"enron/benice-1.3b_s{s}", runs_dir / f"phase4_k3_enron10k_benice-1.3b_s{s}", "native", [3, 5])
        add_run("ENRON", f"enron/huginn-0125_r32_s{s}", runs_dir / f"phase4_k3_enron10k_huginn-0125_r32_s{s}", "native", [3, 5])
        add_run("ENRON", f"enron/smollm2-1.7b_k4_s{s}", runs_dir / f"phase4_ff_k3_enron10k_smollm2-1.7b_k4_s{s}", "native", [3, 5])
    add_run("ENRON", "enron/olmo2-1b_k4_s0", runs_dir / "phase4_ff_k3_enron10k_olmo2-1b_k4_s0", "native", [3, 5])
    add_run("ENRON", "enron/huginn-0125_random_lognorm_s0", runs_dir / "phase4_hdepth_k3_random_lognorm_s0", "native", [3, 5])
    add_run("ENRON", "enron/fft_ouro-1.4b_lr1e-5_s0", runs_dir / "phase4_fft_k3_enron10k_ouro-1.4b_lr1e-5_s0", "fft", [1, 2])

    # ECHR (4 models)
    for m in ["ouro-1.4b", "parcae-1.3b", "smollm2-1.7b", "huginn-0125"]:
        add_run("ECHR", f"echr/{m}_s0", runs_dir / f"phase4_echr_{m}_s0", "native", [3, 5])

    results = {}
    base_cache: Dict[str, dict] = {}
    with Parallel(n_jobs=n_jobs) as par:
        runner = rv.Runner(par)
        for dom, key, fp, bp in targets:
            ft = p1m.Feats.load(fp)
            E = rv.lens_steps(ft.names)
            R = max(E)
            tmap = text_maps[dom]
            s_loss, s_zlib = zlib_score_from_feats(ft, tmap, R)
            loss_m = boot_single_metrics(ft.y, s_loss, ft.groups, runner, n_boot=2000, seed=0)
            zlib_m = boot_single_metrics(ft.y, s_zlib, ft.groups, runner, n_boot=2000, seed=0)

            bkey = f"{dom}:{bp.resolve()}"
            if bkey not in base_cache:
                bf = p1m.Feats.load(bp)
                _, bs_zlib = zlib_score_from_feats(bf, tmap, R)
                base_cache[bkey] = boot_single_metrics(bf.y, bs_zlib, bf.groups, runner, n_boot=2000, seed=0)

            results[key] = {
                "domain": dom,
                "R": R,
                "n": int(len(ft.y)),
                "bb_loss_check": loss_m["auroc"]["point"],
                "zlib": zlib_m,
                "pre_ft_zlib_auroc": base_cache[bkey]["auroc"]["point"],
            }
    return results


# ---------------------------------------------------------------------------
# 2. Retrain-Gold 3 verification checks
# ---------------------------------------------------------------------------

def _eval_p06_perm(task):
    X_h, yp, g_h = task
    oof = np.zeros(len(yp), dtype=np.float64)
    for r in range(5):
        p, _ = rv.cv_task(X_h, yp, g_h, "sgkf", 5, 1000 + r, 0.3, 0, True)
        oof += p
    return float(rv.auroc(yp, oof / 5))


def run_p06_audits(runs_dir: Path, n_perm: int = 200, n_jobs: int = 16) -> dict:
    ret_dirs = [
        runs_dir / f"phase4_tofu_{sp}_ouro-1.4b_retrain_gold_s{s}"
        for sp in ("forget05", "forget10")
        for s in (0, 1, 2)
    ] + [runs_dir / "phase4_tofu_forget05_ouro-2.6b_retrain_gold_s0"]

    out = {}
    with Parallel(n_jobs=n_jobs) as par:
        for d in ret_dirs:
            jp = d / "unlearning_results.json"
            if not jp.exists():
                continue
            j = json.loads(jp.read_text())
            auth = j["authors"]
            tdir = Path(j["target_dir"])
            man = json.loads((tdir / "split_manifest.json").read_text())
            train_set = set(man["train_authors"])
            forget_set = set(auth["forget"])
            holdout_set = set(auth["holdout"])
            holdout_all_set = set(auth["holdout_all"])

            # Check 1: strict disjointness assertions
            assert len(train_set & forget_set) == 0, f"FORGET IN TRAIN: {d}"
            assert len(train_set & holdout_set) == 0, f"HOLDOUT IN TRAIN: {d}"
            assert len(train_set & holdout_all_set) == 0, f"HOLDOUT_ALL IN TRAIN: {d}"
            assert len(forget_set & holdout_set) == 0, f"FORGET & HOLDOUT OVERLAP: {d}"

            # Check 3: Stage-0 training losses
            stage0_losses = j.get("stage0", {}).get("epoch_losses")

            # Check 2: group-label permutation test on retrain_self (heldout QAs)
            fp = d / "features_retrain_gold.npz"
            ft = p1m.Feats.load(fp)
            qa_off = rv.tofu_qa_offset(ft.item_ids)
            held_mask = qa_off >= int(j["args"].get("fit_qas", 12))
            X_h = ft.X[held_mask]
            y_h = ft.y[held_mask]
            g_h = ft.groups[held_mask]

            # Observed SGKF(5) x 10 LoopTrace AUROC on retrain_self (heldout)
            def eval_y(y_vec: np.ndarray, n_rep: int = 10) -> float:
                oof = np.zeros(len(y_vec), dtype=np.float64)
                for r in range(n_rep):
                    p, _ = rv.cv_task(X_h, y_vec, g_h, "sgkf", 5, 1000 + r, 0.3, 0, True)
                    oof += p
                return float(rv.auroc(y_vec, oof / n_rep))

            obs_lt = eval_y(y_h, n_rep=10)
            perms, perm_kind = rv.group_label_perms(y_h, g_h, n_perm, seed=42)
            perm_aucs = np.array(par(delayed(_eval_p06_perm)((X_h, yp, g_h)) for yp in perms), dtype=np.float64)
            p_ge = float((1 + np.sum(perm_aucs >= obs_lt)) / (len(perm_aucs) + 1))
            p_two = float((1 + np.sum(np.abs(perm_aucs - 0.5) >= abs(obs_lt - 0.5))) / (len(perm_aucs) + 1))

            out[d.name] = {
                "disjoint_asserts_passed": True,
                "n_train_authors": len(train_set),
                "n_forget_authors": len(forget_set),
                "n_holdout_authors": len(holdout_set),
                "stage0_epoch_losses": stage0_losses,
                "retrain_self_heldout_lt_auroc": obs_lt,
                "perm_kind": perm_kind,
                "n_perm": len(perm_aucs),
                "perm_null_mean": float(np.mean(perm_aucs)),
                "perm_null_sd": float(np.std(perm_aucs)),
                "perm_null_q95": float(np.percentile(perm_aucs, 95)),
                "perm_p_one_sided": p_ge,
                "perm_p_two_sided": p_two,
            }
            print(f"[p06-audit] {d.name}: obs={obs_lt:.3f} | perm_null={np.mean(perm_aucs):.3f}+-{np.std(perm_aucs):.3f} (q95={np.percentile(perm_aucs,95):.3f}) | p_two={p_two:.3f} | losses={stage0_losses}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. Huginn K1 r<=16 subset rescoring
# ---------------------------------------------------------------------------

def drop_r32_feats(F: p1m.Feats) -> p1m.Feats:
    """Drop every feature referencing step 32 (keeps exact E=[1,2,4,8,16] block structure)."""
    keep_idx = []
    keep_names = []
    rx32 = re.compile(r"(?:^|_)r32(?:$|_)|32$|_16_32$")
    for i, name in enumerate(F.names):
        if rx32.search(name):
            continue
        keep_idx.append(i)
        keep_names.append(name)
    return p1m.Feats(F.X[:, keep_idx], keep_names, F.y, F.groups, F.item_ids)


def run_huginn_k1_r16_subset(runs_dir: Path, n_jobs: int = 16) -> dict:
    out = {}
    with Parallel(n_jobs=n_jobs) as par:
        runner = rv.Runner(par)
        for s in (0, 1, 2):
            d = runs_dir / f"phase4_k1_huginn-0125_r32_s{s}"
            bp = d / "features_base_R32_n640.npz"
            if not bp.exists():
                continue
            bf16 = drop_r32_feats(p1m.Feats.load(bp))
            bl_sc = rv.score_features(bf16, None, seed=s, C=0.3, n_splits=5, n_rep=10, fold_seed=1000, lt_alphas=(0.5,), telemetry=False, runner=runner)
            for ep in (1, 2):
                fp = d / f"features_ft_native_ep{ep}.npz"
                if not fp.exists():
                    continue
                ft16 = drop_r32_feats(p1m.Feats.load(fp))
                rep, _ = rv.evaluate_feats(ft16, bf16, seed=s, C=0.3, n_splits=5, n_rep=10,
                                           fold_seed=1000, n_boot=2000, boot_seed=0, runner=runner, blind=bl_sc)
                cmp = rep["comparisons"]["looptrace_full__vs__best_single_any"]["auroc"]
                bs = rep["aliases"]["best_single_any"]
                rob = (cmp["ci95"][0] > 0) and (cmp["did_p_one_sided"] < 0.05) and (cmp["did_ci95"][0] > 0)
                out[f"s{s}_ep{ep}"] = {
                    "lens_steps": rep["lens_steps"],
                    "n_features": rep["n_features"],
                    "looptrace_full": rep["metrics"]["looptrace_full"]["auroc"]["point"],
                    "best_single_any": bs,
                    "best_single_auroc": rep["metrics"][bs]["auroc"]["point"],
                    "delta_best": cmp["delta"],
                    "delta_best_ci95": cmp["ci95"],
                    "did": cmp["did"],
                    "did_ci95": cmp["did_ci95"],
                    "did_p_one_sided": cmp["did_p_one_sided"],
                    "robust": rob,
                }
                print(f"[huginn-k1-r16] s{s} ep{ep}: LT={out[f's{s}_ep{ep}']['looptrace_full']:.4f} "
                      f"best={bs}({out[f's{s}_ep{ep}']['best_single_auroc']:.4f}) "
                      f"dB={cmp['delta']:+.4f}[{cmp['ci95'][0]:+.4f},{cmp['ci95'][1]:+.4f}] "
                      f"DiD={cmp['did']:+.4f}(p={cmp['did_p_one_sided']:.3f}) {'ROBUST' if rob else 'no'}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 4. Enron Core-Only paired sender-cluster bootstrap CI for I_matched
# ---------------------------------------------------------------------------

def run_core_enron_imatched(runs_dir: Path, n_jobs: int = 16) -> dict:
    pairs = [
        ("parcae_ep4_vs_ep4", "parcae-1.3b", 4, 4),
        ("parcae_ep5_vs_ep5", "parcae-1.3b", 5, 5),
        ("benice_core_ep4_vs_full_ep3", "benice-1.3b", 4, 3),
        ("benice_core_ep5_vs_full_ep4", "benice-1.3b", 5, 4),
    ]
    out = {}
    with Parallel(n_jobs=n_jobs) as par:
        runner = rv.Runner(par)
        for label, model, ep_core, ep_full in pairs:
            dc = runs_dir / f"phase4_core_k3_{model}_core_only_r48_s0"
            df = runs_dir / f"phase4_core_k3_{model}_full_r16_s0"
            bc = sorted(dc.glob("features_base_*.npz"))[0]
            bf = sorted(df.glob("features_base_*.npz"))[0]
            fc = p1m.Feats.load(dc / f"features_ft_native_ep{ep_core}.npz")
            ff = p1m.Feats.load(df / f"features_ft_native_ep{ep_full}.npz")
            bfc = p1m.Feats.load(bc)
            bff = p1m.Feats.load(bf)
            assert np.array_equal(fc.item_ids, ff.item_ids), "item_id mismatch"
            assert np.array_equal(fc.groups, ff.groups), "group mismatch"

            sc_c = rv.score_features(fc, bfc, seed=0, C=0.3, n_splits=5, n_rep=10, fold_seed=1000, lt_alphas=(0.5,), telemetry=False, runner=runner)
            bl_c = rv.score_features(bfc, None, seed=0, C=0.3, n_splits=5, n_rep=10, fold_seed=1000, lt_alphas=(0.5,), telemetry=False, runner=runner)
            sc_f = rv.score_features(ff, bff, seed=0, C=0.3, n_splits=5, n_rep=10, fold_seed=1000, lt_alphas=(0.5,), telemetry=False, runner=runner)
            bl_f = rv.score_features(bff, None, seed=0, C=0.3, n_splits=5, n_rep=10, fold_seed=1000, lt_alphas=(0.5,), telemetry=False, runner=runner)

            def sget(sc_obj, name):
                return sc_obj.S[sc_obj.names.index(name)]

            bs_c = sc_c.alias["best_single_any"]
            bs_f = sc_f.alias["best_single_any"]
            S = np.vstack([
                sget(sc_c, "looptrace_full"), sget(sc_c, bs_c),
                sget(bl_c, "looptrace_full"), sget(bl_c, bs_c),
                sget(sc_f, "looptrace_full"), sget(sc_f, bs_f),
                sget(bl_f, "looptrace_full"), sget(bl_f, bs_f),
            ])
            members = rv.group_members(fc.groups)
            rng = np.random.default_rng(0)
            draws = rng.integers(0, len(members), size=(2000, len(members)))
            pt = np.array([rv.auroc(fc.y, S[j]) for j in range(S.shape[0])])
            boot = runner.boot(fc.y, S, members, draws)[:, :, 0]  # AUROC column
            boot = boot[~np.any(np.isnan(boot), axis=1)]

            db_c_pt = pt[0] - pt[1]
            db_f_pt = pt[4] - pt[5]
            did_c_pt = (pt[0] - pt[1]) - (pt[2] - pt[3])
            did_f_pt = (pt[4] - pt[5]) - (pt[6] - pt[7])

            i_db_pt = db_c_pt - db_f_pt
            i_did_pt = did_c_pt - did_f_pt

            i_db_b = (boot[:, 0] - boot[:, 1]) - (boot[:, 4] - boot[:, 5])
            i_did_b = ((boot[:, 0] - boot[:, 1]) - (boot[:, 2] - boot[:, 3])) - ((boot[:, 4] - boot[:, 5]) - (boot[:, 6] - boot[:, 7]))

            out[label] = {
                "model": model, "ep_core": ep_core, "ep_full": ep_full,
                "best_single_core": float(pt[1]), "best_single_full": float(pt[5]),
                "lt_core": float(pt[0]), "lt_full": float(pt[4]),
                "delta_best_core": float(db_c_pt), "delta_best_full": float(db_f_pt),
                "I_matched_delta_best": {
                    "point": float(i_db_pt),
                    "ci95": [float(np.percentile(i_db_b, 2.5)), float(np.percentile(i_db_b, 97.5))],
                    "p_one_sided": float(np.mean(i_db_b <= 0.0)),
                },
                "I_matched_did": {
                    "point": float(i_did_pt),
                    "ci95": [float(np.percentile(i_did_b, 2.5)), float(np.percentile(i_did_b, 97.5))],
                    "p_one_sided": float(np.mean(i_did_b <= 0.0)),
                },
            }
            print(f"[core-enron-CI] {label}: bs_c={pt[1]:.3f} vs bs_f={pt[5]:.3f} | "
                  f"dB_c={db_c_pt:+.3f} vs dB_f={db_f_pt:+.3f} | "
                  f"I_dB={i_db_pt:+.3f}[{out[label]['I_matched_delta_best']['ci95'][0]:+.3f},{out[label]['I_matched_delta_best']['ci95'][1]:+.3f}] "
                  f"(p={out[label]['I_matched_delta_best']['p_one_sided']:.4f})", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-jobs", type=int, default=16)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--out", default=str(Path(RUNS_DIR) / "phase4_supplemental_audits" / "supplemental_audits.json"))
    args = p.parse_args()

    t0 = time.time()
    runs_dir = Path(RUNS_DIR)
    print("[1/4] Building exact text maps and computing Zlib zero-label baselines...", flush=True)
    tmaps = build_text_maps(runs_dir)
    zlib_res = run_zlib_baselines(runs_dir, tmaps, n_jobs=args.n_jobs)
    print(f"[1/4] Zlib done on {len(zlib_res)} conditions ({time.time() - t0:.1f}s)", flush=True)

    print("[2/4] Running Retrain-Gold 3 verification checks...", flush=True)
    p06_res = run_p06_audits(runs_dir, n_perm=args.n_perm, n_jobs=args.n_jobs)

    print("[3/4] Running Huginn K1 r<=16 subset rescoring...", flush=True)
    hug_res = run_huginn_k1_r16_subset(runs_dir, n_jobs=args.n_jobs)

    print("[4/4] Running Enron Core-Only I_matched paired bootstrap CIs...", flush=True)
    core_res = run_core_enron_imatched(runs_dir, n_jobs=args.n_jobs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {"runtime_s": time.time() - t0, "n_perm": args.n_perm},
        "zlib_baselines": zlib_res,
        "p06_retrain_audits": p06_res,
        "huginn_k1_r16_subset": hug_res,
        "core_enron_imatched": core_res,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[DONE] Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
