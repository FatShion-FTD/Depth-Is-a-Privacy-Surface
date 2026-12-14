#!/usr/bin/env python3
"""Parcae / BeNice full vs core-only LoRA trajectories for matched-memorisation
interpolation of the core-only interaction.

Runs the *unchanged* Phase 1 pipeline (phase1_mia_k123.main, read-only) on K1 (TOFU 80/80/40, 4 QAs per author) or
Enron-10k with:
  --mode full       Phase 1 LoRA targets (c_q / c_k / c_v / c_proj in prelude + core + coda; PARCAE_LORA_TARGETS)
  --mode core_only  only transformer.core_block.*.attn.{c_q,c_k,c_v,c_proj} (phase2_mia_defense.CORE_TARGET_REGEX)
Data split, feature schema, optimiser (AdamW wd 0.01, clip 1.0, bs 4 x accum 4), Parcae num_steps_pair (4, 4), lens
steps (1,2,4,8) and seeded feature extraction are Phase 1's; only the LoRA target set and rank differ.
Budget gate (asserted before training): full@r16 == core@r48 LoRA parameters (4,718,592 for the 1.3B models; computed by
phase2_mia_defense.lora_budget), and the trainable parameter count of the injected model == the budget of (mode, r);
core-only injection is also checked module-by-module with phase2_mia_defense.verify_core_only.

Every epoch in --epochs is evaluated (default K1 1,2,3,4; Enron 1,2,3,4,5), so the (member NLL, AUROC) curves of
full-r16 / core-r16 / core-r48 can be interpolated at matched memorisation without extrapolation (ExitKL protocol).
Per epoch, results_native.json gets a "phase4" block with phase2_mia_defense.nll_utility (member / non-member NLL at R
and the per-step NLL gaps) and quick E0 scores (rv.score_features: best_single_any, looptrace_full, permuted_dim,
Delta_best, Delta_PD, blind DiD point estimates). CIs: phase4_reeval.py / phase4_feature_ablation.py (family CORE).

Base features: a same-seed sibling (Parcae's random initial state is seeded per row) with identical data / steps is
symlinked and recorded as config.base_cache (E0 then shares that sibling's blind): seed 0 -> phase1_k1_<model> /
phase3_k3_enron10k_<model>; any seed -> phase4_k1_<model>_s<seed> / phase4_k3_enron10k_<model>_s<seed> and the other
phase4_core_* runs of the same dataset / model / seed.

Output dir (default): <runs>/phase4_core_{k1|k3}_{model}_{mode}_r{r}_s{seed}

Usage:
  python scripts/phase4_core_matched.py --dataset k1 --model parcae-1.3b --mode core_only --lora-r 48 --seed 0
  python scripts/phase4_core_matched.py --dataset k1 --model benice-1.3b --mode full --lora-r 16 --seed 1 --save-lora
  python scripts/phase4_core_matched.py --dataset enron --model parcae-1.3b --mode core_only --lora-r 48 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_common as pc  # noqa: E402

MODELS = ("parcae-1.3b", "benice-1.3b")
DATASETS = {"k1": "k1_calibration", "enron": "k3_enron10k"}
ISO_PARAMS_1P3B = 4_718_592
STATE: dict = {}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--mode", required=True, choices=("full", "core_only"))
    p.add_argument("--lora-r", type=int, default=16, help="16 (Phase 1 / 2) or 48 (iso-parameter core-only)")
    p.add_argument("--epochs", default=None, help="evaluated epochs (default k1 1,2,3,4; enron 1,2,3,4,5)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-4, help="Phase 1 K1 / Phase 2 core-only / Phase 3 Enron value")
    p.add_argument("--batch-size", type=int, default=None, help="feature-extraction batch (default k1 8, enron 16)")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--save-lora", action="store_true")
    p.add_argument("--no-base-link", action="store_true")
    p.add_argument("--no-budget-assert", action="store_true", help="record budget mismatches instead of aborting")
    p.add_argument("--no-quick-e0", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8, help="CPU workers of the quick E0 scoring")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = pc.runs_dir()
    mode_p1 = DATASETS[args.dataset]
    ds = "k1" if args.dataset == "k1" else "k3"
    epochs = args.epochs or ("1,2,3,4" if ds == "k1" else "1,2,3,4,5")
    ep_list = sorted({int(e) for e in epochs.split(",")})
    bs = args.batch_size or (8 if ds == "k1" else 16)
    out_dir = Path(args.out_dir) if args.out_dir else runs / f"phase4_core_{ds}_{args.model}_{args.mode}_r{args.lora_r}_s{args.seed}"

    import phase2_mia_defense as p2m  # noqa: PLC0415  (read-only: CORE_TARGET_REGEX, verify_core_only, lora_budget)
    import torch  # noqa: PLC0415

    m = pc.p1m()
    E = list(m.DEFAULT_STEPS["parcae"])

    # ------------------------------------------------------------------ same-seed sibling base features
    base_link = None
    if not args.no_base_link:
        sib = []
        if args.seed == 0:
            sib += [runs / f"phase1_k1_{args.model}"] if ds == "k1" else [runs / f"phase3_k3_enron10k_{args.model}"]
        sib += [runs / (f"phase4_k1_{args.model}_s{args.seed}" if ds == "k1" else f"phase4_k3_enron10k_{args.model}_s{args.seed}")]
        sib += [runs / f"phase4_core_{ds}_{args.model}_{mo}_r{r}_s{args.seed}" for mo in ("full", "core_only")
                for r in (16, 48) if (mo, r) != (args.mode, args.lora_r)]  # fmt: skip
        match = {"max_len": args.max_len}
        if ds == "k1":
            match["qas_per_author"] = 4
        else:
            match.update(k3_members=1000, k3_nonmembers=10000)
        base_link = pc.find_sibling_base(sib, model=args.model, mode=mode_p1, E=E, seed=args.seed, match=match)
        if base_link is not None:
            pc.link_base(out_dir, base_link)

    # ------------------------------------------------------------------ in-memory patches (this process only)
    orig_load, orig_peft = m.load_looped_model, m.get_parcae_peft_model
    full_targets = list(m.LORA_TARGETS["parcae"])

    def budget_loader(name, *a, **k):
        adapter = orig_load(name, *a, **k)
        if adapter.arch != "parcae":
            raise SystemExit(f"{name}: arch {adapter.arch} != parcae")
        b16, b48, br = (p2m.lora_budget(adapter.model, r) for r in (16, 48, args.lora_r))
        iso = {"full_r16": b16["phase1_full_lora_params"], "core_r48": b48["core_only_lora_params"],
               "core_r16": b16["core_only_lora_params"], "full_r48": b48["phase1_full_lora_params"]}  # fmt: skip
        expected = br["phase1_full_lora_params"] if args.mode == "full" else br["core_only_lora_params"]
        STATE.update(budget=br, iso=iso, expected_trainable=expected,
                     expected_core=sorted(n for n, _ in adapter.model.named_modules() if p2m.CORE_NAME_RE.fullmatch(n)))
        print(f"[core-matched] LoRA budget full@16={iso['full_r16']:,} core@48={iso['core_r48']:,} "
              f"core@16={iso['core_r16']:,} | this run ({args.mode}, r={args.lora_r}): {expected:,}", flush=True)  # fmt: skip
        problems = []
        if iso["full_r16"] != iso["core_r48"]:
            problems.append(f"full@16 {iso['full_r16']} != core@48 {iso['core_r48']}")
        if iso["full_r16"] != ISO_PARAMS_1P3B:
            problems.append(f"full@16 {iso['full_r16']} != {ISO_PARAMS_1P3B} (Phase 2 iso-parameter count)")
        if not STATE["expected_core"]:
            problems.append("no core attention modules found")
        if problems:
            STATE["budget_problems"] = problems
            if not args.no_budget_assert:
                raise AssertionError("; ".join(problems))
        return adapter

    def checked_peft(model, cfg):
        want = p2m.CORE_TARGET_REGEX if args.mode == "core_only" else full_targets
        got = cfg.target_modules if isinstance(cfg.target_modules, str) else sorted(cfg.target_modules)
        if got != (want if isinstance(want, str) else sorted(want)):
            raise AssertionError(f"{args.mode}: LoRA target_modules {cfg.target_modules!r} != {want!r}")
        if int(cfg.r) != args.lora_r:
            raise AssertionError(f"LoRA rank {cfg.r} != --lora-r {args.lora_r}")
        pm = orig_peft(model, cfg)
        if args.mode == "core_only":
            info = p2m.verify_core_only(pm, STATE["expected_core"])
        else:
            from peft.tuners.lora import LoraLayer  # noqa: PLC0415

            train = [(n, p.numel()) for n, p in pm.named_parameters() if p.requires_grad]
            bad = [n for n, _ in train if "lora_" not in n]
            if bad:
                raise AssertionError(f"non-LoRA trainable tensors: {bad[:5]}")
            wrapped = [n for n, mod in pm.named_modules() if isinstance(mod, LoraLayer)]
            regions = {r: sum(f".transformer.{r}." in f".{n}" for n in wrapped) for r in ("prelude", "core_block", "coda")}
            info = {"trainable_param_count": int(sum(k for _, k in train)), "n_trainable_tensors": len(train),
                    "n_lora_modules": len(wrapped), "lora_modules_by_region": regions}  # fmt: skip
        n = info["trainable_param_count"]
        STATE["trainable"] = info
        print(f"[core-matched] {args.mode} r={args.lora_r}: {info['n_lora_modules']} LoRA modules, {n:,} trainable params",
              flush=True)  # fmt: skip
        if n != STATE["expected_trainable"]:
            msg = f"trainable {n:,} != budget {STATE['expected_trainable']:,} for ({args.mode}, r={args.lora_r})"
            STATE.setdefault("budget_problems", []).append(msg)
            if not args.no_budget_assert:
                raise AssertionError(msg)
        return pm

    m.load_looped_model = budget_loader
    m.get_parcae_peft_model = checked_peft
    if args.mode == "core_only":
        m.LORA_TARGETS["parcae"] = p2m.CORE_TARGET_REGEX

    argv = ["--mode", mode_p1, "--model", args.model, "--device", args.device, "--out-dir", out_dir, "--seed", args.seed,
            "--epochs", ",".join(map(str, ep_list)), "--lr", repr(args.lr), "--lora-r", args.lora_r,
            "--batch-size", bs, "--max-len", args.max_len]  # fmt: skip
    if args.save_lora:
        argv.append("--save-lora")
    try:
        pc.run_phase1(argv)
    finally:
        m.load_looped_model, m.get_parcae_peft_model = orig_load, orig_peft
        m.LORA_TARGETS["parcae"] = full_targets
    if "trainable" not in STATE:
        raise RuntimeError("LoRA injection check did not run")
    torch.cuda.empty_cache()

    base_path = pc.resolved_base_of(out_dir, max(E))
    losses = (json.loads((out_dir / "results_native.json").read_text()).get("finetune") or {}).get("epoch_losses", [])
    block: dict = {
        "script": "phase4_core_matched", "dataset": args.dataset, "lora_mode": args.mode, "lora_r": args.lora_r,
        "lora_targets": p2m.CORE_TARGET_REGEX if args.mode == "core_only" else full_targets,
        "lora_budget": STATE.get("budget"), "iso_parameter_counts": STATE.get("iso"),
        "trainable": STATE.get("trainable"), "budget_problems": STATE.get("budget_problems", []),
        "base_linked_from": str(base_link) if base_link else None,
        "train_loss_by_epoch": {str(i + 1): v for i, v in enumerate(losses)},
        "utility_by_epoch": pc.nll_by_epoch(out_dir, "native", base_path) if base_path else None,
    }  # fmt: skip
    if not args.no_quick_e0:
        q = pc.quick_e0(out_dir, "native", seed=args.seed, n_jobs=args.n_jobs, base_path=base_path)
        block["quick_e0"] = q
        u = block["utility_by_epoch"] or {}
        block["matched_curve"] = [
            {"epoch": int(ep), "member_nll_rR": (u.get(ep) or {}).get("member_nll_rR_mean"),
             "nonmember_nll_rR": (u.get(ep) or {}).get("nonmember_nll_rR_mean"),
             "best_single_any": v["best_single_any"], "best_single_any_auroc": v["best_single_any_auroc"],
             "looptrace_full_auroc": v["looptrace_full_auroc"], "permuted_dim_auroc": v["permuted_dim_auroc"],
             "delta_best": v["delta_best"], "delta_pd": v["delta_pd"], "did_best": v.get("did_best"),
             "did_pd": v.get("did_pd")}
            for ep, v in sorted(q.get("epochs", {}).items(), key=lambda kv: int(kv[0]))
        ]  # fmt: skip
    pc.augment_results(out_dir, "native", block, base_cache=base_link,
                       config_updates={"lora_mode": args.mode, "dataset": args.dataset})  # fmt: skip


if __name__ == "__main__":
    main()
