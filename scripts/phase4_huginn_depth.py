#!/usr/bin/env python3
"""Huginn-0125 fine-tuning depth vs the mid-loop single-readout peak.

All Phase 1 Huginn LoRA runs trained with num_steps = (4, 4) (8 recurrences); the strongest single readout was r = 8.
This wrapper re-runs the *unchanged* Phase 1 K1 / Enron-10k pipeline (phase1_mia_k123.main, read-only) with three
training-depth regimes and lens steps through r = 32, so the peak can be compared with the adaptation depth:

  fixed_4_4       num_steps = (4 no-grad, 4 grad)   = Phase 1 recipe (8 recurrences)
  fixed_8_8       num_steps = (8, 8)                = 16 recurrences, backprop through 8
  random_lognorm  Huginn pre-training sampler (raven_modeling_minimal.randomized_iteration_sampler, training branch):
                  rate ~ LogNormal(log(mean_recurrence) - sigma^2 / 2, sigma), p = Poisson(rate) + 1 total recurrences;
                  backprop window truncated to the last k = min(--backprop-depth, p) steps (default 4 instead of the
                  pre-training 8, to fit 24 GB), n = p - k no-grad steps; p capped at --depth-cap. One draw per
                  micro-step (Huginn trains at B = 1), from a NumPy generator seeded by --seed (the torch RNG stream --
                  LoRA init, dropout, Huginn's random initial state -- is untouched, so the three regimes share it).

Evaluation is the Phase 1 feature extraction at the deployment readouts E = --steps (default 1,2,4,8,16,32; R = 32).
Branch A (peak tracks training depth): best single step 8 under fixed_4_4 -> 16 under fixed_8_8.
Branch B (intrinsic mid-loop peak): under random_lognorm the best single step is still < R.
After training, quick E0 scoring (rv.score_features, SGKF x 10) of every saved epoch is stored in results_native.json
under "phase4" (per-step single / zero-label AUROCs, peak step, Delta_best / Delta_PD + blind DiD point estimates);
bootstrap CIs come from phase4_reeval.py / phase4_feature_ablation.py, which discover phase4_hdepth_* run dirs.

Output dir (default): <runs>/phase4_hdepth_{k1|k3}_{mode}_s{seed}; files identical to Phase 1 (results_native.json,
features_base_R32_n*.npz, features_ft_native_ep*.npz, scores_native_ep*.npz, lora_native/ with --save-lora).
fixed_4_4 is the baseline recipe: if phase4_{k1|k3_enron10k}_huginn-0125_r32_s{seed} already finished with the same
epochs / steps / lr, the run is skipped (use --no-skip-duplicate to force it).

Usage:
  python scripts/phase4_huginn_depth.py --train-depth-mode fixed_8_8 --mode k1_calibration --seed 0 --save-lora
  python scripts/phase4_huginn_depth.py --train-depth-mode random_lognorm --mode k1_calibration --seed 0 --save-lora
  python scripts/phase4_huginn_depth.py --train-depth-mode random_lognorm --mode k3_enron10k --epochs 3,5 --save-lora
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_common as pc  # noqa: E402

MODEL = "huginn-0125"
DEPTH_MODES = ("fixed_4_4", "fixed_8_8", "random_lognorm")
FIXED = {"fixed_4_4": (4, 4), "fixed_8_8": (8, 8)}
P1_MODES = {"k1_calibration": "k1", "k3_enron10k": "k3"}
BASE_HUGINN_RUNS = {"k1_calibration": "phase4_k1_huginn-0125_r32_s{s}", "k3_enron10k": "phase4_k3_enron10k_huginn-0125_r32_s{s}"}


class DepthSampler:
    """Huginn pre-training recurrence sampler with a truncated backprop window (NumPy RNG, own stream)."""

    def __init__(self, seed: int, mean_recurrence: int, backprop_depth: int, sigma: float, cap: int):
        if mean_recurrence < 1 or backprop_depth < 1 or cap < 1:
            raise ValueError("mean recurrence / backprop depth / cap must be >= 1")
        self.rng = np.random.default_rng([seed, 20250125])
        self.mean_recurrence, self.k_max, self.sigma, self.cap = mean_recurrence, backprop_depth, sigma, cap
        # raven: t = mean_recurrence - mean_backprop_depth, s = mean_backprop_depth, mu = log(t + s) - sigma^2 / 2
        self.mu = math.log(mean_recurrence) - sigma**2 / 2
        self.draws: list = []

    def draw(self) -> tuple:
        rate = float(self.rng.lognormal(self.mu, self.sigma))
        p_raw = int(self.rng.poisson(rate)) + 1
        p = min(p_raw, self.cap)
        k = min(self.k_max, p)
        self.draws.append((p_raw, p, k))
        return p - k, k

    def summary(self) -> dict:
        if not self.draws:
            return {"n_draws": 0}
        a = np.array(self.draws)
        tot, raw = a[:, 1], a[:, 0]
        hist, edges = np.histogram(tot, bins=np.arange(0, self.cap + 9, 4))
        return {"n_draws": int(len(a)), "mean_total_recurrence": float(tot.mean()), "median_total": float(np.median(tot)),
                "p05_p95_total": [float(np.percentile(tot, 5)), float(np.percentile(tot, 95))],
                "mean_total_uncapped": float(raw.mean()), "frac_capped": float(np.mean(raw > self.cap)),
                "mean_grad_steps": float(a[:, 2].mean()), "frac_total_le_8": float(np.mean(tot <= 8)),
                "hist_total": {"edges": edges.tolist(), "counts": hist.tolist()},
                "params": {"mean_recurrence": self.mean_recurrence, "backprop_depth": self.k_max, "sigma": self.sigma,
                           "cap": self.cap, "mu": self.mu}}  # fmt: skip


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-depth-mode", required=True, choices=DEPTH_MODES)
    p.add_argument("--mode", default="k1_calibration", choices=tuple(P1_MODES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", default=None, help="evaluated epochs (default k1 1,2; k3 3,5)")
    p.add_argument("--steps", default="1,2,4,8,16,32", help="deployment lens steps E (R = max)")
    p.add_argument("--lr", type=float, default=2e-4, help="learning rate (default 2e-4)")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--save-lora", action="store_true")
    p.add_argument("--mean-recurrence", type=int, default=32, help="Huginn config mean_recurrence")
    p.add_argument("--backprop-depth", type=int, default=4, help="truncated backprop window (pre-training: 8)")
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--depth-cap", type=int, default=64, help="max total recurrences per micro-step")
    p.add_argument("--no-base-link", action="store_true", help="always extract the pre-LoRA base features")
    p.add_argument("--no-skip-duplicate", action="store_true", help="run fixed_4_4 even if the baseline r32 run exists")
    p.add_argument("--no-quick-e0", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8, help="CPU workers of the quick E0 scoring")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = pc.runs_dir()
    ds = P1_MODES[args.mode]
    E = [int(s) for s in args.steps.split(",")]
    if E != sorted(set(E)) or E[0] < 1:
        raise SystemExit("--steps must be increasing positive integers")
    epochs = args.epochs or ("1,2" if ds == "k1" else "3,5")
    ep_list = sorted({int(e) for e in epochs.split(",")})
    out_dir = Path(args.out_dir) if args.out_dir else runs / f"phase4_hdepth_{ds}_{args.train_depth_mode}_s{args.seed}"
    base_run = runs / BASE_HUGINN_RUNS[args.mode].format(s=args.seed)

    if args.train_depth_mode == "fixed_4_4" and not args.no_skip_duplicate and (base_run / "results_native.json").exists():
        cfg = json.loads((base_run / "results_native.json").read_text()).get("config", {})
        same = (list(cfg.get("E", [])) == E and set(ep_list) <= set(cfg.get("epochs_eval", []))
                and abs(float(cfg.get("lr_resolved", -1)) - args.lr) < 1e-12
                and list(cfg.get("huginn_train_steps", [])) == [4, 4] and int(cfg.get("seed", -1)) == args.seed
                and int(cfg.get("max_len", -1)) == args.max_len)  # fmt: skip
        if same:
            print(f"[hdepth] fixed_4_4 == baseline run {base_run} (same E / epochs / lr / seed); skipping "
                  "(--no-skip-duplicate to rerun). Downstream scripts read that directory directly.")  # fmt: skip
            return

    m = pc.p1m()
    base_link = None
    if not args.no_base_link:
        cands = [base_run] + [runs / f"phase4_hdepth_{ds}_{dm}_s{args.seed}" for dm in DEPTH_MODES if dm != args.train_depth_mode]
        # Huginn's random initial state is seeded per forward (seed = --seed) -> same seed required
        base_link = pc.find_sibling_base(cands, model=MODEL, mode=args.mode, E=E, seed=args.seed,
                                         match={"max_len": args.max_len})  # fmt: skip
        if base_link is not None:
            pc.link_base(out_dir, base_link)

    n_k = FIXED.get(args.train_depth_mode, (4, 4))  # random_lognorm: placeholder, replaced per micro-step
    argv = ["--mode", args.mode, "--model", MODEL, "--device", args.device, "--out-dir", out_dir, "--seed", args.seed,
            "--steps", pc.steps_str(E), "--epochs", ",".join(map(str, ep_list)), "--lr", repr(args.lr),
            "--batch-size", 1, "--max-len", args.max_len, "--huginn-train-steps", n_k[0], n_k[1]]  # fmt: skip
    if args.save_lora:
        argv.append("--save-lora")

    sampler = None
    if args.train_depth_mode == "random_lognorm":
        sampler = DepthSampler(args.seed, args.mean_recurrence, args.backprop_depth, args.sigma, args.depth_cap)
        orig_train_loss = m.train_loss

        def random_depth_train_loss(adapter, peft_model, seqs, pad, a, gate_loss):
            if adapter.arch != "huginn":
                raise AssertionError("random_lognorm depth is defined for Huginn only")
            keep = a.huginn_train_steps
            a.huginn_train_steps = sampler.draw()
            try:
                return orig_train_loss(adapter, peft_model, seqs, pad, a, gate_loss)
            finally:
                a.huginn_train_steps = keep

        m.train_loss = random_depth_train_loss  # in-memory override for this process only

    pc.run_phase1(argv)

    js_path = out_dir / "results_native.json"
    if not js_path.exists():
        raise SystemExit(f"Phase 1 did not write {js_path}")
    base_path = pc.resolved_base_of(out_dir, max(E))
    block: dict = {
        "script": "phase4_huginn_depth", "train_depth_mode": args.train_depth_mode,
        "train_num_steps": list(n_k) if sampler is None else "random_lognorm",
        "train_total_recurrence": sum(n_k) if sampler is None else sampler.summary().get("mean_total_recurrence"),
        "sampler": sampler.summary() if sampler is not None else None,
        "base_linked_from": str(base_link) if base_link else None,
        "wave1_reference_dir": str(wave1),
    }  # fmt: skip
    if not args.no_quick_e0:
        q = pc.quick_e0(out_dir, "native", seed=args.seed, n_jobs=args.n_jobs, base_path=base_path)
        block["quick_e0"] = q
        block["peak"] = {ep: {"best_single_any_step": v["best_single_any_step"],
                              "best_zero_label_minkpp20_step": max(v["minkpp20_auroc_by_step"],
                                                                   key=v["minkpp20_auroc_by_step"].get),
                              "single_auroc_by_step": v["single_auroc_by_step"]}
                         for ep, v in q.get("epochs", {}).items()}  # fmt: skip
    upd = {"train_depth_mode": args.train_depth_mode}
    if sampler is not None:
        upd["huginn_train_steps"] = "random_lognorm"  # the per-micro-step draws are summarised in phase4.sampler
    pc.augment_results(out_dir, "native", block, base_cache=base_link, config_updates=upd)
    for ep, v in (block.get("peak") or {}).items():
        print(f"[hdepth] {args.train_depth_mode} ep{ep}: best single step r={v['best_single_any_step']} "
              f"(training recurrences {block['train_total_recurrence']}) | zero-label peak r={v['best_zero_label_minkpp20_step']}")


if __name__ == "__main__":
    main()
