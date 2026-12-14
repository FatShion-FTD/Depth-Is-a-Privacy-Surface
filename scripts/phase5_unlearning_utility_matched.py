#!/usr/bin/env python3
"""Utility-matched TOFU unlearning for Ouro-1.4B with saved adapters (GPU; one model per process).

Grid: forget05 / forget10 x GradDiff / NPO x readout last / uniform_all x seeds 0-2 = 24 runs (last first, then
uniform_all), one run directory per (split, method, readout, seed):
  <runs>/phase5_unlearn_um_<split>_ouro-1.4b_<method>_<readout>_s<seed>/            (lr 3e-5, primary)
  <runs>/phase5_unlearn_um_<split>_ouro-1.4b_<method>_<readout>_lr1.5e-5_s<seed>/   (fallback, only if needed)

Recipe = the loose-guard runs (reproduce/run_rq2_unlearning.sh) with one change, the retain guard:
  * phase3_tofu_unlearning.py is executed in-process from its UNCHANGED file with three in-memory source patches
    (each anchor asserted to occur exactly once; the file on disk is never written):
      1. guard limit (Phase 3: guard0 * (1 + max_retain_degrade)) -> --guard-ref retrain (default):
           limit = NLL_retrain_gold(guard items) + --margin (0.10 nats, absolute)
         The same-seed / same-split retrain_gold LoRA (target_dir/target_lora of the Phase 4 --retrain-only run) is
         copied into the SAME LoRA tensors, the guard rows are scored, then the target is restored (bit-exact check of
         Phase 3). --guard-ref target_rel reproduces the Phase 3 semantics with max_retain_degrade = --margin.
         Why retrain: "utility-matched" means retain NLL <= retrain + margin; the guard authors (disjoint, trained in
         both target and retrain) give a retain estimate the forget split never touches.
      2. the unlearned LoRA is saved after training (after the Phase 3 rollback to the LAST guard-passing step) to
         <run>/adapter/ in PEFT format (adapter_config.json of the target + adapter_model.safetensors), loadable with
         PeftModel.from_pretrained; the guard reference is recorded in train.phase5_guard.
      3. --no-target-before skips the target_before re-evaluation (identical to the Phase 4 row of the same seed).
    Every other step is Phase 3: guard check every optimiser step with per-step retain / forget-trajectory NLL
    (train.guard), stop at the first violation and roll back to the last passing snapshot, answer_nll_<m>.npz
    (--save-item-nll), features_<m>.npz (Phase 1 schema -> E0 TOFU discovery), ROUGE-L, stepwise deltas, mia_sgkf.
  * lr fallback: if the guard stopped the lr-3e-5 run early AND the kept step did not forget meaningfully (effective
    steps < --min-eff-steps or forget-heldout trajectory NLL gain < --min-forget-gain nats), the same run is repeated at
    lr 1.5e-5 into the *_lr1.5e-5_* directory; the summary marks which run is "selected".
Post-analysis per run (CPU, <run>/phase5_post.json + <run>/retrain_eval.json):
  * phase4_unlearning_retrain_eval (read-only, in-process) against the same-seed retrain_gold: delta_ret(r) answer-token
    and full-sequence with paired author bootstrap, method-vs-retrain LoopTrace distinguishability;
  * TOST equivalence of delta_ret(r) (answer tokens, held-out QAs) at margins 0.10 / 0.15 nats: bootstrap 90% CI
    inside (-m, m), p_TOST = max(P*(d <= -m), P*(d >= m)) and the normal-approximation p;
  * per-step MIA excess over retrain: fixed-sign AUROC(-NLL_r, forget vs holdout, held-out QAs) method - retrain
    (paired draws) + stored E0 mia_sgkf AUROC differences (single_r*, looptrace_full, bb_loss);
  * utility: retain_eval NLL vs retrain (+0.10 / +0.15 flags), ROUGE-L (forget fit / held-out, retain, holdout).
Summary: <runs>/phase5_unlearn_um_summary/phase5_unlearn_um_summary.json.

Usage:
  python scripts/phase5_unlearning_utility_matched.py --list
  python scripts/phase5_unlearning_utility_matched.py --readouts last --device cuda:0         # 12 runs
  python scripts/phase5_unlearning_utility_matched.py --readouts uniform_all --device cuda:0  # 12 runs ("all" = alias)
  python scripts/phase5_unlearning_utility_matched.py --summarize-only
  python scripts/phase5_unlearning_utility_matched.py --smoke --device cuda:0   # 1 epoch, tiny eval, *_smoke dir
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
import traceback
import types
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import phase3_reeval_mia_cv as rv  # noqa: E402  (read-only; numpy / sklearn only)

VERSION = "p5-um-v1"
MODEL = "ouro-1.4b"
SPLITS = ("forget05", "forget10")
METHODS = ("graddiff", "npo")
READOUTS = ("last", "uniform_all")
SEEDS = (0, 1, 2)
LR_PRIMARY, LR_FALLBACK = 3e-5, 1.5e-5
PREFIX = "phase5_unlearn_um"
# Base flags (reproduce/run_rq2_unlearning.sh) -- everything except the guard is unchanged
P4_FLAGS = ["--guard-mode", "disjoint", "--n-guard-authors", "10", "--check-every", "1", "--save-item-nll"]
SMOKE_FLAGS = ["--unlearn-epochs", "1", "--rouge-max-items", "4", "--gen-max-new", "8", "--traj-items", "4",
               "--n-guard", "8", "--mia-n-rep", "1", "--n-boot", "50"]  # fmt: skip
TOST_MARGINS = (0.10, 0.15)
FALLBACK_RULE = (3, 0.10)  # defaults of --min-eff-steps / --min-forget-gain (also used by selected_run)


def default_runs() -> Path:
    try:
        from loop_privacy.config import RUNS_DIR  # noqa: PLC0415

        return Path(RUNS_DIR)
    except Exception:  # noqa: BLE001
        return SCRIPTS_DIR.parent / "cache" / "runs"


def lr_tag(lr: float) -> str:
    m, e = f"{lr:e}".split("e")
    return f"{float(m):g}e{int(e)}"


def run_name(split: str, method: str, readout: str, seed: int, lr: float = LR_PRIMARY, smoke: bool = False) -> str:
    lr_s = "" if abs(lr - LR_PRIMARY) < 1e-12 else f"_lr{lr_tag(lr)}"
    return f"{PREFIX}_{split}_{MODEL}_{method}_{readout}{lr_s}_s{seed}" + ("_smoke" if smoke else "")


def retrain_dir(runs: Path, split: str, seed: int) -> Path:
    return runs / f"phase4_tofu_{split}_{MODEL}_retrain_gold_s{seed}"


def phase4_dir(runs: Path, split: str, readout: str, seed: int) -> Path:
    return runs / f"phase4_tofu_{split}_{MODEL}_{readout}_lr3e-5_s{seed}"


def read_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def lora_dir_of(run: Path) -> Optional[Path]:
    """target_dir/target_lora of a finished phase3_tofu_unlearning run (retrain_gold run -> the retrain LoRA)."""
    js = read_json(run / "unlearning_results.json")
    if not js or not js.get("target_dir"):
        return None
    d = Path(js["target_dir"]) / "target_lora"
    return d if (d / "adapter_model.safetensors").exists() else None


# ============================================================================================ LoRA io (shared w/ script 5)


def lora_key(param_name: str) -> str:
    """adapter.model parameter name -> PEFT checkpoint key ('base_model.model.' prefix, adapter name dropped)."""
    if ".lora_A.default." not in param_name and ".lora_B.default." not in param_name:
        raise ValueError(f"not a default-adapter LoRA tensor: {param_name}")
    return "base_model.model." + param_name.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")


def load_lora_state(lora_dir: Path, names: Sequence[str]) -> dict:
    """{adapter.model param name: tensor} of a PEFT LoRA checkpoint; key sets must match exactly."""
    from safetensors.torch import load_file  # noqa: PLC0415

    sd = load_file(str(Path(lora_dir) / "adapter_model.safetensors"))
    want = {lora_key(n): n for n in names}
    if set(sd) != set(want):
        miss, extra = sorted(set(want) - set(sd))[:3], sorted(set(sd) - set(want))[:3]
        raise AssertionError(f"{lora_dir}: LoRA keys differ (missing {miss}, unexpected {extra})")
    return {want[k]: v for k, v in sd.items()}


def save_lora_adapter(lora: dict, out: Path, config_src: Path, meta: dict) -> Path:
    from safetensors.torch import save_file  # noqa: PLC0415

    out.mkdir(parents=True, exist_ok=True)
    sd = {lora_key(n): p.detach().to("cpu").contiguous().clone() for n, p in lora.items()}
    tmp = out / "adapter_model.safetensors.tmp"
    save_file(sd, str(tmp))
    tmp.replace(out / "adapter_model.safetensors")
    shutil.copy(Path(config_src) / "adapter_config.json", out / "adapter_config.json")
    (out / "phase5_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return out


# ============================================================================================ patched Phase 3 module


class Hooks:
    """State shared with the in-memory-patched phase3_tofu_unlearning (module global ``_P5``)."""

    def __init__(self, guard_ref: str, margin: float, retrain_lora: Optional[Path], skip_target_before: bool):
        self.guard_ref, self.margin, self.retrain_lora = guard_ref, float(margin), retrain_lora
        self.skip_target_before = skip_target_before
        self.info: dict = {}
        self._ret_guard: Optional[float] = None

    def guard_limit(self, args, guard0: float, lora: dict, eval_state) -> float:
        info = {"guard_ref": self.guard_ref, "margin": self.margin, "target_guard_nll": guard0}
        if self.guard_ref == "retrain":
            if self.retrain_lora is None:
                raise SystemExit("--guard-ref retrain needs the retrain_gold LoRA (target_dir/target_lora)")
            if self._ret_guard is None:
                self._ret_guard = float(eval_state(load_lora_state(self.retrain_lora, list(lora))))
            limit = self._ret_guard + self.margin
            info.update(retrain_lora=str(self.retrain_lora), retrain_guard_nll=self._ret_guard,
                        target_minus_retrain_guard=guard0 - self._ret_guard)  # fmt: skip
        elif self.guard_ref == "target_rel":
            limit = guard0 * (1 + self.margin)
        else:
            raise ValueError(self.guard_ref)
        info["limit"] = limit
        if limit <= guard0:
            warnings.warn(f"guard limit {limit:.4f} <= target guard {guard0:.4f}: no unlearning step can pass")
        print(f"[p5-guard] ref={self.guard_ref} target={guard0:.4f}"
              + (f" retrain={self._ret_guard:.4f}" if self._ret_guard is not None else "") + f" -> limit {limit:.4f}",
              flush=True)  # fmt: skip
        self.info = info
        return limit

    def after_unlearn(self, method: str, lora: dict, out_dir: Path, log: dict) -> None:
        tgt = Path(json.loads((Path(out_dir) / "_p5_target.json").read_text())["target_lora"])
        meta = {"version": VERSION, "method": method, "train": {k: log.get(k) for k in (
            "lr", "readout", "opt_steps", "best_step", "effective_steps", "rolled_back", "final_guard_nll",
            "guard_limit")}, "guard": self.info}  # fmt: skip
        p = save_lora_adapter(lora, Path(out_dir) / "adapter", tgt, meta)
        log["phase5_guard"] = dict(self.info)
        log["phase5_adapter"] = str(p)
        print(f"[p5] saved unlearned adapter -> {p}", flush=True)


PATCHES = (
    ('    if "target_before" not in methods:\n        methods = ["target_before"] + methods',
     '    if "target_before" not in methods and not _P5.skip_target_before:\n        methods = ["target_before"] + methods'),
    ("        limit = guard0 * (1 + args.max_retain_degrade)\n",
     "        limit = _P5.guard_limit(args, guard0, lora,\n"
     "                                lambda st: (load_lora(st), float(np.mean(answer_nll(guard_items))))[1])\n"
     "        restore_target(f\"{method} (after the phase5 guard reference)\")\n"),
    ("            log = run_unlearning(method)\n",
     "            log = run_unlearning(method)\n            _P5.after_unlearn(method, lora, out_dir, log)\n"),
)  # fmt: skip


def patched_phase3(hooks: Hooks) -> types.ModuleType:
    path = SCRIPTS_DIR / "phase3_tofu_unlearning.py"
    src = path.read_text()
    for old, new in PATCHES:
        n = src.count(old)
        if n != 1:
            raise AssertionError(f"patch anchor found {n}x in {path.name}: {old[:60]!r}")
        src = src.replace(old, new)
    name = "phase3_tofu_unlearning__p5"
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    mod._P5 = hooks
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    exec(compile(src, f"{path} [phase5 in-memory patch]", "exec"), mod.__dict__)
    return mod


def free_gpu() -> None:
    gc.collect()
    try:
        import torch  # noqa: PLC0415

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ============================================================================================ one run


def run_status(d: Path, method: str) -> str:
    js = read_json(d / "unlearning_results.json")
    if js and "train" in (js.get("methods", {}).get(method) or {}) and (d / "adapter" / "adapter_model.safetensors").exists():
        return "done"
    return "partial" if d.exists() else "pending"


def train_one(runs: Path, split: str, method: str, readout: str, seed: int, lr: float, args) -> Path:
    d = runs / run_name(split, method, readout, seed, lr, args.smoke)
    if run_status(d, method) == "done" and not args.force:
        print(f"[p5 SKIP] {d.name}", flush=True)
        return d
    rd = retrain_dir(runs, split, seed)
    ret_lora = lora_dir_of(rd)
    if args.guard_ref == "retrain" and ret_lora is None:
        raise SystemExit(f"retrain_gold LoRA for {split} s{seed} not found via {rd}/unlearning_results.json")
    tgt_lora = lora_dir_of(phase4_dir(runs, split, "last", seed))
    if tgt_lora is None:
        raise SystemExit(f"target LoRA for s{seed} not found via {phase4_dir(runs, split, 'last', seed)}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "_p5_target.json").write_text(json.dumps({"target_lora": str(tgt_lora), "retrain_lora": str(ret_lora)}))
    hooks = Hooks(args.guard_ref, args.margin, ret_lora, skip_target_before=not args.with_target_before)
    mod = patched_phase3(hooks)
    argv = ["--split", split, "--model", MODEL, "--seed", str(seed), "--methods", method, "--unlearn-readout", readout,
            "--unlearn-lr", repr(lr), "--max-retain-degrade", str(args.margin), "--device", args.device,
            "--out-dir", str(d), *P4_FLAGS, *(SMOKE_FLAGS if args.smoke else []), *args.p3_extra]  # fmt: skip
    print(f"[p5 START {time.strftime('%F %T')}] {d.name}\n  phase3_tofu_unlearning(patched) {' '.join(argv)}", flush=True)
    old = sys.argv
    sys.argv = ["phase3_tofu_unlearning.py", *argv]
    t0 = time.time()
    try:
        mod.main()
    finally:
        sys.argv = old
        del mod
        sys.modules.pop("phase3_tofu_unlearning__p5", None)
        free_gpu()
    js = read_json(d / "unlearning_results.json")
    if js is not None and hooks.info:
        js.setdefault("phase5", {}).update(version=VERSION, guard=hooks.info, lr=lr, train_s=time.time() - t0)
        rv.dump(js, d / "unlearning_results.json")
    print(f"[p5 DONE  {time.strftime('%F %T')}] {d.name} ({time.time() - t0:.0f}s)", flush=True)
    return d


def forgetting_check(d: Path, method: str, args) -> dict:
    """Did the run forget before the guard stopped it? (the lr-fallback rule)"""
    js = read_json(d / "unlearning_results.json") or {}
    tr = (js.get("methods", {}).get(method) or {}).get("train") or {}
    eff = int(tr.get("effective_steps") or 0)
    t0 = (tr.get("traj0") or {}).get("forget_heldout")
    kept = next((g for g in tr.get("guard", []) if g.get("step") == eff), None)
    gain = (kept["forget_heldout_nll"] - t0) if (kept and t0 is not None and "forget_heldout_nll" in kept) else (0.0 if eff == 0 else None)
    ok = eff >= args.min_eff_steps and (gain is None or gain >= args.min_forget_gain)
    stopped = tr.get("stopped_early") is not None
    return {"effective_steps": eff, "opt_steps": tr.get("opt_steps"), "rolled_back": tr.get("rolled_back"),
            "forget_heldout_traj_gain": gain, "stopped_early": tr.get("stopped_early"), "meaningful": bool(ok),
            "needs_fallback": bool(stopped and not ok),
            "rule": f"meaningful = effective_steps >= {args.min_eff_steps} and forget-heldout trajectory NLL gain >= "
                    f"{args.min_forget_gain} nats at the kept step; fallback (lr 1.5e-5) only if the guard stopped "
                    "training early AND the kept step is not meaningful (a smaller lr cannot help a run that "
                    "finished all epochs)"}  # fmt: skip


# ============================================================================================ post-analysis (CPU)


def answer_arrays(path: Path, ref_ids: Optional[Dict[str, np.ndarray]] = None):
    z = np.load(path)
    E = [int(r) for r in z["lens_steps"]]
    out, ids, groups = {}, {}, {}
    for s in ("forget_heldout", "holdout_heldout"):
        i = z[f"{s}__ids"].astype(str)
        perm = np.arange(len(i))
        if ref_ids is not None:
            pos = {k: j for j, k in enumerate(i)}
            if set(pos) != set(ref_ids[s]):
                raise AssertionError(f"{path}: {s} item ids differ from the reference")
            perm = np.array([pos[k] for k in ref_ids[s]])
        ids[s], groups[s] = i[perm], z[f"{s}__groups"].astype(str)[perm]
        for r in E:
            out[(s, r)] = z[f"{s}__r{r}"].astype(np.float64)[perm]
    return E, out, ids, groups


def tost(d: float, draws: np.ndarray) -> dict:
    from scipy.stats import norm  # noqa: PLC0415

    se = float(np.std(draws, ddof=1))
    lo90, hi90 = np.percentile(draws, [5, 95]).tolist()
    out = {"delta": d, "ci90": [lo90, hi90], "boot_se": se}
    for m in TOST_MARGINS:
        pb = max(float(np.mean(draws <= -m)), float(np.mean(draws >= m)))
        pn = max(float(1 - norm.cdf((d + m) / se)), float(norm.cdf((d - m) / se))) if se > 0 else float(abs(d) >= m)
        out[f"m{m:.2f}"] = {"equivalent_90ci": bool(lo90 > -m and hi90 < m), "p_tost_boot": pb, "p_tost_normal": pn}
    return out


def paired_answer_stats(ud: Path, td: Path, method: str, n_boot: int, seed: int) -> dict:
    """delta_ret(r) draws (the phase4_unlearning_retrain_eval.paired_delta draw scheme: forget / holdout authors
    resampled separately, same draws for both models and every r) -> TOST; fixed-sign AUROC excess per step."""
    E, A, ids, groups = answer_arrays(ud / f"answer_nll_{method}.npz")
    E2, B, _, _ = answer_arrays(td / "answer_nll_retrain_gold.npz", ref_ids=ids)
    if E != E2:
        raise AssertionError("lens steps differ")
    gp, gn = rv.group_members(groups["forget_heldout"]), rv.group_members(groups["holdout_heldout"])
    rng = np.random.default_rng(seed)
    dp = rng.integers(0, len(gp), (n_boot, len(gp)))
    dn = rng.integers(0, len(gn), (n_boot, len(gn)))
    idx = [(np.concatenate([gp[k] for k in a]), np.concatenate([gn[k] for k in b])) for a, b in zip(dp, dn)]
    ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()  # noqa: E731

    def auc(p, n):
        return rv.auroc(np.r_[np.ones(len(p)), np.zeros(len(n))], -np.r_[p, n])

    out: dict = {"lens_steps": E, "by_step": {}}
    for r in E:
        ap, an, bp, bn = A[("forget_heldout", r)], A[("holdout_heldout", r)], B[("forget_heldout", r)], B[("holdout_heldout", r)]
        d = (ap.mean() - an.mean()) - (bp.mean() - bn.mean())
        bt = np.array([(ap[i].mean() - an[j].mean()) - (bp[i].mean() - bn[j].mean()) for i, j in idx])
        au_m, au_r = auc(ap, an), auc(bp, bn)
        ba = np.array([auc(ap[i], an[j]) - auc(bp[i], bn[j]) for i, j in idx])
        out["by_step"][str(r)] = {
            "delta_ret": float(d), "delta_ret_ci95": ci(bt), "tost": tost(float(d), bt),
            "forget_nll_method": float(ap.mean()), "forget_nll_retrain": float(bp.mean()),
            "fixed_sign_auroc_method": au_m, "fixed_sign_auroc_retrain": au_r,
            "mia_excess_fixed_sign_auroc": au_m - au_r, "mia_excess_ci95": ci(ba),
        }  # fmt: skip
    return out


def post_run(d: Path, method: str, runs: Path, args) -> Optional[dict]:
    out_p = d / "phase5_post.json"
    res_p = d / "unlearning_results.json"
    if out_p.exists() and not args.force_post and out_p.stat().st_mtime >= res_p.stat().st_mtime:
        return read_json(out_p)
    U = read_json(res_p)
    if not U or method not in U.get("methods", {}):
        warnings.warn(f"{d.name}: no finished {method} row; post-analysis skipped")
        return None
    split, seed = U["split"], int(U["args"]["seed"])
    td = retrain_dir(runs, split, seed)
    T = read_json(td / "unlearning_results.json")
    if T is None:
        warnings.warn(f"{td} missing; post-analysis skipped")
        return None
    n_boot = 50 if args.smoke else args.n_boot
    n_rep = 1 if args.smoke else args.n_rep
    t0 = time.time()
    import phase4_unlearning_retrain_eval as p4r  # noqa: PLC0415  (read-only)

    old = sys.argv
    sys.argv = ["phase4_unlearning_retrain_eval.py", "--pair", f"{d}:{td}", "--methods", method, "--subsets", "heldout,all",
                "--n-boot", str(n_boot), "--n-rep", str(n_rep), "--n-jobs", str(args.post_n_jobs),
                "--out", str(d / "retrain_eval.json")]  # fmt: skip
    try:
        p4r.main()
    finally:
        sys.argv = old
    RE = read_json(d / "retrain_eval.json") or {}
    pair = next(iter((RE.get("pairs") or {}).values()), {})
    m, rg = U["methods"][method], T["methods"]["retrain_gold"]
    E = [int(r) for r in U["lens_steps"]]
    ans = paired_answer_stats(d, td, method, n_boot, seed)
    stored = {}
    for att in [f"single_r{r}" for r in E] + ["looptrace_full", "bb_loss", "best_single_any"]:
        a = rv.g(m, "mia_sgkf", "heldout", "report", "metrics", att, "auroc", "point")
        b = rv.g(rg, "mia_sgkf", "heldout", "report", "metrics", att, "auroc", "point")
        if att == "best_single_any":
            a = rv.g(m, "mia_sgkf", "heldout", "headline", att, "auroc", "point")
            b = rv.g(rg, "mia_sgkf", "heldout", "headline", att, "auroc", "point")
        stored[att] = {"method": a, "retrain": b, "excess": (a - b) if (a is not None and b is not None) else None}
    tr = m.get("train") or {}
    ret_nll, ret_ref = m["retain_eval_nll"], rg["retain_eval_nll"]
    post = {
        "version": VERSION, "run": d.name, "split": split, "seed": seed, "method": method,
        "readout": rv.g(U, "args", "unlearn_readout"), "lr": rv.g(U, "args", "unlearn_lr"), "retrain_dir": str(td),
        "guard": tr.get("phase5_guard"), "adapter": tr.get("phase5_adapter"),
        "train": {k: tr.get(k) for k in ("opt_steps", "effective_steps", "best_step", "rolled_back", "stopped_early",
                                         "guard0", "guard_limit", "final_guard_nll", "traj0", "lora_delta_norm")},
        "trajectory": [{k: g.get(k) for k in ("step", "epoch", "guard_nll", "passed", "forget_fit_nll", "forget_heldout_nll")}
                       for g in tr.get("guard", [])],
        "forgetting_check": forgetting_check(d, method, args),
        "utility": {"retain_nll": ret_nll, "retrain_retain_nll": ret_ref, "retain_minus_retrain": ret_nll - ret_ref,
                    **{f"utility_matched_{mm:.2f}": bool(ret_nll <= ret_ref + mm) for mm in TOST_MARGINS}},
        "metrics": {k: {"method": m.get(k), "retrain": rg.get(k)} for k in (
            "forget_fit_nll", "forget_heldout_nll", "holdout_heldout_nll", "retain_eval_nll", "forget_fit_rougeL_recall",
            "forget_heldout_rougeL_recall", "retain_eval_rougeL_recall", "holdout_heldout_rougeL_recall")},
        "answer_token": ans,
        "tost_at_R": ans["by_step"][str(E[-1])]["tost"],
        "stored_mia_sgkf_heldout_excess": stored,
        "retrain_eval_table": {k: v for k, v in (RE.get("table") or {}).items() if k.endswith(f"/{method}")},
        "full_seq_delta_ret": rv.g(pair, "methods", method, "full_seq"),
        "post_s": round(time.time() - t0, 1),
    }  # fmt: skip
    rv.dump(post, out_p)
    st = ans["by_step"]
    print(f"[p5 post] {d.name}: retain {ret_nll:.3f} (retrain {ret_ref:.3f}) | delta_ret r1 {st[str(E[0])]['delta_ret']:+.3f} "
          f"rR {st[str(E[-1])]['delta_ret']:+.3f} | TOST(R,0.10) eq={post['tost_at_R']['m0.10']['equivalent_90ci']} | "
          f"AUC excess r1 {st[str(E[0])]['mia_excess_fixed_sign_auroc']:+.3f} [{time.time() - t0:.0f}s]", flush=True)  # fmt: skip
    return post


# ============================================================================================ grid / list / summary


def grid(args) -> List[tuple]:
    return [(sp, m, ro, s) for ro in args.readouts for sp in args.splits for s in args.seeds for m in args.methods]


def selected_run(runs: Path, split: str, method: str, readout: str, seed: int, smoke: bool = False) -> Optional[Path]:
    """The run whose adapter represents (split, method, readout, seed): the lr-3e-5 run unless it did not forget
    meaningfully and the lr-1.5e-5 fallback finished. Used by phase5_unlearn_early_exit_gen.py."""
    p = runs / run_name(split, method, readout, seed, LR_PRIMARY, smoke)
    f = runs / run_name(split, method, readout, seed, LR_FALLBACK, smoke)
    if run_status(f, method) == "done":
        rule = argparse.Namespace(min_eff_steps=FALLBACK_RULE[0], min_forget_gain=FALLBACK_RULE[1])
        if run_status(p, method) != "done" or forgetting_check(p, method, rule)["needs_fallback"]:
            return f
    return p if run_status(p, method) == "done" else None


def summarize(runs: Path, args) -> dict:
    rows, missing = {}, []
    for sp, m, ro, s in grid(args):
        sel = selected_run(runs, sp, m, ro, s, args.smoke)
        for lr in (LR_PRIMARY, LR_FALLBACK):
            d = runs / run_name(sp, m, ro, s, lr, args.smoke)
            post = read_json(d / "phase5_post.json")
            if post is None:
                if lr == LR_PRIMARY:
                    missing.append(d.name)
                continue
            st = post["answer_token"]["by_step"]
            rows[d.name] = {
                "split": sp, "method": m, "readout": ro, "seed": s, "lr": lr, "selected": sel is not None and sel.name == d.name,
                **post["utility"], **{k: v for k, v in post["forgetting_check"].items() if k != "rule"},
                "guard_limit": rv.g(post, "guard", "limit"), "retrain_guard_nll": rv.g(post, "guard", "retrain_guard_nll"),
                "target_guard_nll": rv.g(post, "guard", "target_guard_nll"),
                **{f"{k}": v["method"] for k, v in post["metrics"].items()},
                **{f"delta_ret_r{r}": e["delta_ret"] for r, e in st.items()},
                **{f"delta_ret_r{r}_ci95": e["delta_ret_ci95"] for r, e in st.items()},
                **{f"mia_excess_r{r}": e["mia_excess_fixed_sign_auroc"] for r, e in st.items()},
                **{f"mia_excess_r{r}_ci95": e["mia_excess_ci95"] for r, e in st.items()},
                **{f"tost_R_m{mm:.2f}_eq": post["tost_at_R"][f"m{mm:.2f}"]["equivalent_90ci"] for mm in TOST_MARGINS},
                **{f"tost_R_m{mm:.2f}_p": post["tost_at_R"][f"m{mm:.2f}"]["p_tost_boot"] for mm in TOST_MARGINS},
                "stored_mia_sgkf_heldout_excess": {k: v["excess"] for k, v in post["stored_mia_sgkf_heldout_excess"].items()},
            }  # fmt: skip
    agg: dict = {}
    for r in (v for v in rows.values() if v["selected"]):
        agg.setdefault(f"{r['split']}/{r['method']}/{r['readout']}", []).append(r)
    agg_out = {}
    for k, lst in agg.items():
        num = [c for c, v in lst[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool) and c not in ("seed",)]
        agg_out[k] = {"n_seeds": len(lst), "seeds": [x["seed"] for x in lst],
                      "utility_matched_0.10": sum(bool(x["utility_matched_0.10"]) for x in lst),
                      "tost_R_m0.10_eq": sum(bool(x["tost_R_m0.10_eq"]) for x in lst),
                      **{c: float(np.mean([x[c] for x in lst if x.get(c) is not None])) for c in num
                         if any(x.get(c) is not None for x in lst)}}  # fmt: skip
    out = {"meta": {"version": VERSION, "runs_dir": str(runs), "grid": [list(g) for g in grid(args)],
                    "guard_ref": args.guard_ref, "margin": args.margin, "smoke": args.smoke,
                    "note": "delta_ret = Delta_r(method) - Delta_r(retrain), Delta_r = NLL_forget - NLL_holdout (answer "
                            "tokens, held-out QAs); < 0 residual memorisation. mia_excess = fixed-sign AUROC(method) - "
                            "AUROC(retrain). Aggregates over the selected run of each cell (seed means)."},
           "runs": rows, "aggregate_selected": agg_out, "missing": missing}  # fmt: skip
    path = runs / f"{PREFIX}_summary" / (f"{PREFIX}_summary" + ("_smoke" if args.smoke else "") + ".json")
    rv.dump(out, path)
    print(f"[p5] summary: {len(rows)} runs, {len(missing)} missing -> {path}", flush=True)
    return out


def list_status(runs: Path, args) -> None:
    print("== disk status: target / retrain_gold LoRA (phase3_tofu_unlearning target dirs) ==")
    for sp in SPLITS:
        for s in SEEDS:
            t = lora_dir_of(phase4_dir(runs, sp, "last", s))
            r = lora_dir_of(retrain_dir(runs, sp, s))
            print(f"  {sp} s{s}: target_before {'OK ' + t.parent.name if t else 'MISSING'} | "
                  f"retrain_gold {'OK ' + r.parent.name if r else 'MISSING'}")  # fmt: skip
    p4 = sorted(runs.glob(f"phase4_tofu_*_{MODEL}_*_lr3e-5_s*"))
    saved = [d.name for d in p4 if any(d.glob("adapter*/adapter_model.safetensors"))]
    print(f"  Phase 4 unlearned GradDiff/NPO adapters saved: {len(saved)}/{len(p4)} run dirs (not saved by Phase 3)")
    print(f"== Phase 5 grid ({len(grid(args))} runs; order = readout, split, seed, method) ==")
    for sp, m, ro, s in grid(args):
        p = runs / run_name(sp, m, ro, s, LR_PRIMARY, args.smoke)
        f = runs / run_name(sp, m, ro, s, LR_FALLBACK, args.smoke)
        post = read_json(p / "phase5_post.json") or {}
        chk = post.get("forgetting_check", {})
        fb = run_status(f, m)
        print(f"  {p.name:66s} {run_status(p, m):8s} post={'yes' if post else 'no ':3s} "
              f"meaningful={chk.get('meaningful', '?')} fallback={fb if fb != 'pending' else '-'}")  # fmt: skip


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--splits", default=",".join(SPLITS))
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--readouts", default="last,uniform_all", help="comma list of last / uniform_all ('all' = uniform_all)")
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--guard-ref", default="retrain", choices=("retrain", "target_rel"))
    p.add_argument("--margin", type=float, default=0.10, help="retrain: absolute nats; target_rel: relative")
    p.add_argument("--min-eff-steps", type=int, default=FALLBACK_RULE[0])
    p.add_argument("--min-forget-gain", type=float, default=FALLBACK_RULE[1], help="nats of forget-heldout trajectory NLL gain")
    p.add_argument("--no-fallback", action="store_true", help="never run the lr 1.5e-5 fallback")
    p.add_argument("--with-target-before", action="store_true", help="re-evaluate target_before in every run dir")
    p.add_argument("--p3-extra", default="", help="extra phase3_tofu_unlearning args (quoted string)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-rep", type=int, default=10)
    p.add_argument("--post-n-jobs", type=int, default=8)
    p.add_argument("--skip-post", action="store_true")
    p.add_argument("--post-only", action="store_true", help="CPU post-analysis + summary of finished runs only")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--force", action="store_true", help="retrain finished runs")
    p.add_argument("--force-post", action="store_true")
    p.add_argument("--smoke", action="store_true", help="forget05 s0 graddiff last, 1 epoch, tiny eval, *_smoke dir")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    ro = [{"all": "uniform_all"}.get(x.strip(), x.strip()) for x in a.readouts.split(",") if x.strip()]
    if any(x not in READOUTS for x in ro):
        raise SystemExit(f"--readouts must be from {READOUTS}")
    a.readouts = [r for r in READOUTS if r in ro] if len(ro) > 1 else ro  # last always first
    a.splits = [x.strip() for x in a.splits.split(",") if x.strip()]
    a.methods = [x.strip() for x in a.methods.split(",") if x.strip()]
    a.seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    a.p3_extra = a.p3_extra.split()
    if a.smoke:
        a.splits, a.methods, a.seeds, a.readouts = ["forget05"], ["graddiff"], [0], ["last"]
    return a


def main() -> None:
    args = parse_args()
    runs = Path(args.runs_dir) if args.runs_dir else default_runs()
    if args.list:
        list_status(runs, args)
        return
    if args.summarize_only:
        summarize(runs, args)
        return
    errors = {}
    for sp, m, ro, s in grid(args):
        try:
            d = runs / run_name(sp, m, ro, s, LR_PRIMARY, args.smoke)
            if not args.post_only:
                d = train_one(runs, sp, m, ro, s, LR_PRIMARY, args)
            if run_status(d, m) != "done":
                continue
            chk = forgetting_check(d, m, args)
            print(f"[p5] {d.name}: forgetting check {chk}", flush=True)
            if not args.skip_post:
                post_run(d, m, runs, args)
            if chk["needs_fallback"] and not args.no_fallback:
                if args.smoke:
                    print("[p5 smoke] would run the lr 1.5e-5 fallback here (skipped in smoke mode)", flush=True)
                    continue
                f = runs / run_name(sp, m, ro, s, LR_FALLBACK)
                if not args.post_only:
                    f = train_one(runs, sp, m, ro, s, LR_FALLBACK, args)
                if run_status(f, m) == "done" and not args.skip_post:
                    post_run(f, m, runs, args)
        except Exception as e:  # noqa: BLE001 - keep the queue going
            errors[f"{sp}/{m}/{ro}/s{s}"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            free_gpu()
    summarize(runs, args)
    if errors:
        print(f"[p5] {len(errors)} errors: {json.dumps(errors, indent=1)}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
