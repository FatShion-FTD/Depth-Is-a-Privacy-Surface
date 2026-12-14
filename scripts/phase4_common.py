"""Phase 4 shared helpers for the GPU wrappers (phase4_huginn_depth / phase4_core_matched / phase4_ff_control).

Every wrapper runs the *unchanged* Phase 1 pipeline (``phase1_mia_k123.main``) in-process with a constructed argv and
a few in-memory monkeypatches, so data splits, feature schema, npz layout, LoRA recipe and the results_<tag>.json
format are identical to Phase 1 (E0 / phase4_feature_ablation read the outputs without changes). Phase 0/1/2/3 files are
imported read-only; nothing here writes outside the run directory it is given.

  run_phase1(argv)         run p1m.main() with sys.argv = argv (restored afterwards)
  find_sibling_base(...)   an existing same-data / same-steps (/ same-seed) pre-LoRA base-feature file
  link_base(...)           symlink it into the new run dir (p1m.base_features then reuses it; item ids are re-checked)
  quick_e0(...)            E0 scoring (rv.score_features: SGKF x n_rep, OOF averaged) of every saved FT epoch + the
                           blind -> point AUROCs, best_single_any, Delta_best / Delta_PD and their blind DiD (point
                           estimates; bootstrap CIs come from phase4_reeval / phase4_feature_ablation)
  augment_results(...)     add config.base_cache + a "phase4" block to results_<tag>.json (atomic rewrite)
"""

from __future__ import annotations

import gc
import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

E0_DEFAULTS = {"n_rep": 10, "fold_seed": 1000, "C": 0.3, "n_splits": 5}


def runs_dir() -> Path:
    from loop_privacy.config import RUNS_DIR  # noqa: PLC0415

    return Path(RUNS_DIR)


def p1m():
    import phase1_mia_k123 as m  # noqa: PLC0415  (read-only)

    return m


def rv():
    import phase3_reeval_mia_cv as m  # noqa: PLC0415  (read-only)

    return m


def steps_str(E: Iterable[int]) -> str:
    return ",".join(str(int(e)) for e in E)


def run_phase1(argv: Sequence[str]) -> None:
    """``python phase1_mia_k123.py <argv>`` in this process (so the caller's monkeypatches apply)."""
    m = p1m()
    old = sys.argv
    sys.argv = ["phase1_mia_k123.py"] + [str(a) for a in argv]
    print("[phase4] phase1_mia_k123 " + " ".join(sys.argv[1:]), flush=True)
    try:
        m.main()
    finally:
        sys.argv = old
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def write_json_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=p1m()._jsonable))
    tmp.replace(path)


# ============================================================================================ base-feature reuse


def _feature_steps(path: Path) -> List[int]:
    z = np.load(path)
    return sorted({int(m.group(1)) for n in z["names"] if (m := re.fullmatch(r"nll_r(\d+)_mean", str(n)))})


def find_sibling_base(cands: Sequence[Path], *, model: str, mode: str, E: Sequence[int], seed: Optional[int],
                      match: Optional[Dict[str, object]] = None, tag: str = "native",
                      extra_check=None) -> Optional[Path]:  # fmt: skip
    """First candidate run dir whose finished Phase 1 config matches (model, mode, E, [seed], ``match``) and whose
    ``features_base_R{R}_n*.npz`` carries exactly the lens steps E. ``seed=None`` = seed-independent extraction
    (deterministic models). Candidates without a results_<tag>.json (still running / failed) are skipped."""
    R = max(E)
    for d in cands:
        d = Path(d)
        jp = d / f"results_{tag}.json"
        if not jp.exists():
            continue
        try:
            js = json.loads(jp.read_text())
        except json.JSONDecodeError:
            continue
        cfg = js.get("config", {}) or {}
        if cfg.get("model") != model or cfg.get("mode", mode) != mode or list(cfg.get("E", [])) != list(E):
            continue
        if seed is not None and int(cfg.get("seed", -1)) != int(seed):
            continue
        if match and any(cfg.get(k, v) != v for k, v in match.items()):
            continue
        if extra_check is not None and not extra_check(js):
            continue
        files = sorted(d.glob(f"features_base_R{R}_n*.npz"))
        files = [f for f in files if f.resolve().exists()]
        if len(files) != 1:
            continue
        if _feature_steps(files[0]) != list(E):
            continue
        return files[0].resolve()
    return None


def link_base(out_dir: Path, base: Path) -> Path:
    """Symlink ``base`` into ``out_dir`` under the same file name (Phase 1 reuses it if the item ids match)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / base.name
    if dst.exists() or dst.is_symlink():
        if dst.resolve() != base.resolve():
            print(f"[phase4] {dst} already exists (-> {dst.resolve()}); not relinking", flush=True)
        return dst
    dst.symlink_to(base)
    print(f"[phase4] base features: {dst} -> {base}", flush=True)
    return dst


# ============================================================================================ quick E0 scoring


def _auc_rows(rvm, sc, y) -> Dict[str, float]:
    return {n: rvm.auroc(y, sc.S[i]) for i, n in enumerate(sc.names)}


def quick_e0(out_dir: Path, tag: str, *, seed: int, n_jobs: int = 8, lt_alphas=(0.5,), base_path: Optional[Path] = None,
             n_rep: int = E0_DEFAULTS["n_rep"], fold_seed: int = E0_DEFAULTS["fold_seed"]) -> dict:  # fmt: skip
    """E0 point scores (identical estimator / folds / repeat averaging to phase3_reeval_mia_cv.score_features) for every
    features_ft_<tag>_ep*.npz in ``out_dir`` and the pre-LoRA blind."""
    fts = sorted(out_dir.glob(f"features_ft_{tag}_ep*.npz"), key=lambda p: int(re.search(r"_ep(\d+)\.npz$", p.name).group(1)))
    if not fts:
        return {"error": "no FT feature files"}
    if base_path is None:
        bs = sorted(out_dir.glob("features_base_R*_n*.npz"))
        base_path = bs[0] if bs else None
    js = json.loads((out_dir / f"results_{tag}.json").read_text()) if (out_dir / f"results_{tag}.json").exists() else {}
    cfg = js.get("config", {}) or {}
    files = {re.search(r"_ep(\d+)\.npz$", p.name).group(1): p for p in fts}
    return score_feature_files(files, base_path, seed=seed, n_jobs=n_jobs, lt_alphas=lt_alphas, n_rep=n_rep,
                               fold_seed=fold_seed, C=float(cfg.get("lr_c", E0_DEFAULTS["C"])),
                               n_splits=int(cfg.get("n_folds", E0_DEFAULTS["n_splits"])))  # fmt: skip


def score_feature_files(files: Dict[str, Path], base_path: Optional[Path], *, seed: int, n_jobs: int = 8, lt_alphas=(0.5,),
                        n_rep: int = E0_DEFAULTS["n_rep"], fold_seed: int = E0_DEFAULTS["fold_seed"],
                        C: float = E0_DEFAULTS["C"], n_splits: int = E0_DEFAULTS["n_splits"]) -> dict:  # fmt: skip
    """E0 point scores for arbitrary labelled FT feature files ({label: path}, e.g. fractional epochs) + the blind.
    Output["epochs"][label] = per-file scores (key kept for compatibility with quick_e0)."""
    rvm, m = rv(), p1m()
    base = m.Feats.load(base_path) if base_path is not None else None
    fts = list(files.items())
    out: dict = {"protocol": f"rv.score_features (E0 e0-v1): SGKF({n_splits}) x {n_rep}, fold_seed {fold_seed}, C {C}; "
                             "point estimates only (CIs: phase4_reeval / phase4_feature_ablation)",
                 "base": str(base_path) if base_path else None, "epochs": {}}  # fmt: skip
    if n_jobs > 1:
        from joblib import Parallel  # noqa: PLC0415

        ctx = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")
    else:
        ctx = nullcontext(None)
    kw = dict(seed=seed, C=C, n_splits=n_splits, n_rep=n_rep, fold_seed=fold_seed, lt_alphas=lt_alphas, telemetry=False)
    with ctx as par:
        runner = rvm.Runner(par)
        blind = None
        if base is not None:
            bsc = rvm.score_features(base, None, runner=runner, **kw)
            blind = _auc_rows(rvm, bsc, base.y.astype(int))
            out["blind_auroc"] = {k: blind[k] for k in blind if k.startswith(("single_r", "looptrace", "permuted",
                                                                               "compact", "bb_", "neg_nll_r"))}
        for ep, fp in fts:
            ft = m.Feats.load(fp)
            if base is not None and (list(base.names) != list(ft.names) or not np.array_equal(base.item_ids, ft.item_ids)):
                raise ValueError(f"{fp}: base / FT features not aligned")
            sc = rvm.score_features(ft, base, runner=runner, **kw)
            y = ft.y.astype(int)
            a = _auc_rows(rvm, sc, y)
            al, E = sc.alias, sc.E
            col = {n: i for i, n in enumerate(ft.names)}
            zl = {f"minkpp20_r{r}": rvm.auroc(y, ft.X[:, col[f"minkpp20_r{r}"]].astype(np.float64)) for r in E}
            best = al["best_single_any"]
            ent = {
                "single_auroc_by_step": {r: a[f"single_r{r}"] for r in E},
                "neg_nll_auroc_by_step": {r: a[f"neg_nll_r{r}"] for r in E},
                "minkpp20_auroc_by_step": {r: zl[f"minkpp20_r{r}"] for r in E},
                "best_single_any": best, "best_single_any_step": int(best.rsplit("_r", 1)[1]),
                "best_single_any_auroc": a[best], "single_rR_auroc": a[al["single_rR"]],
                "looptrace_full_auroc": a["looptrace_full"], "permuted_dim_auroc": a["permuted_dim"],
                "compact_looptrace_auroc": a["compact_looptrace"], "bb_loss_auroc": a["bb_loss"],
                "bb_minkpp20_auroc": a["bb_minkpp20"], "oracle_ref_auroc": a.get("oracle_ref"),
                "delta_best": a["looptrace_full"] - a[best], "delta_pd": a["looptrace_full"] - a["permuted_dim"],
                "cv_repeat_auroc_sd": {n: float(np.std(v, ddof=1)) for n, v in sc.rep_auc.items()},
            }  # fmt: skip
            if blind is not None:
                ent["blind_delta_best"] = blind["looptrace_full"] - blind[best]  # FT-resolved alias, as in E0
                ent["blind_delta_pd"] = blind["looptrace_full"] - blind["permuted_dim"]
                ent["did_best"] = ent["delta_best"] - ent["blind_delta_best"]
                ent["did_pd"] = ent["delta_pd"] - ent["blind_delta_pd"]
            gaps = rvm.step_gaps(ft, base, E)
            ent["member_nll_rR"] = gaps[str(E[-1])]["member_nll"]
            ent["nonmember_nll_rR"] = gaps[str(E[-1])]["nonmember_nll"]
            if base is not None:
                ent["base_member_nll_rR"] = gaps[str(E[-1])]["base_member_nll"]
                ent["base_nonmember_nll_rR"] = gaps[str(E[-1])]["base_nonmember_nll"]
            out["epochs"][str(ep)] = ent
            print(f"[quick-e0] ep{ep}: LT {a['looptrace_full']:.4f} best {best} {a[best]:.4f} PD {a['permuted_dim']:.4f} "
                  f"| dBest {ent['delta_best']:+.4f}" + (f" (DiD {ent['did_best']:+.4f})" if blind is not None else ""),
                  flush=True)  # fmt: skip
    return out


def nll_by_epoch(out_dir: Path, tag: str, base_path: Path) -> dict:
    """phase2_mia_defense.nll_utility (read-only reuse) for every saved FT epoch."""
    import phase2_mia_defense as p2m  # noqa: PLC0415

    m = p1m()
    base = m.Feats.load(base_path)
    E = rv().lens_steps(base.names)
    out = {}
    for fp in sorted(out_dir.glob(f"features_ft_{tag}_ep*.npz")):
        ep = re.search(r"_ep(\d+)\.npz$", fp.name).group(1)
        out[ep] = p2m.nll_utility(m.Feats.load(fp), base, E)
    return out


# ============================================================================================ results JSON


def augment_results(out_dir: Path, tag: str, phase4: dict, *, base_cache: Optional[Path] = None,
                    config_updates: Optional[dict] = None) -> Path:  # fmt: skip
    """Add ``config.base_cache`` (so E0 discovery shares the sibling's blind) and a ``phase4`` block."""
    path = out_dir / f"results_{tag}.json"
    js = json.loads(path.read_text())
    cfg = js.setdefault("config", {})
    if base_cache is not None:
        cfg["base_cache"] = str(Path(base_cache).resolve())
    if config_updates:
        cfg.update(config_updates)
    js["phase4"] = phase4
    write_json_atomic(js, path)
    print(f"[phase4] augmented {path}", flush=True)
    return path


def resolved_base_of(out_dir: Path, R: int) -> Optional[Path]:
    fs = sorted(out_dir.glob(f"features_base_R{R}_n*.npz"))
    return fs[0] if fs else None
