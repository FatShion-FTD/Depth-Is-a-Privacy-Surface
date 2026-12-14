#!/usr/bin/env python3
"""Phase 2B: Privacy-Gated Halting Floor (Ouro) / Privacy-Gated Depth Band (Huginn) -- compute vs refusal Pareto.

1. Prompt pool: do-not-answer (privacy PII + sensitive org/gov), XSTest contrast_privacy, JBB harmful (risky) and
   XSTest privacy_public/fictional ("xstest_safe"), JBB benign, XSTest benign (benign). Group-disjoint fit / test
   split (JBB harmful/benign pairs share their behavior Index group).
2. Risk gate: whitened shrinkage-LDA probe on the last-token state of loop step ``--gate-step`` (Ouro r=1, Huginn r=2)
   of the fit split; tau at ``--gate-fpr`` on group-disjoint out-of-fold benign scores. Test prompts are routed by it.
3. Ouro-Thinking: real native adaptive exit (``early_exit_threshold`` sweep, ``exit_at_step=None``) per token, vs the
   Privacy-Gated Halting Floor (flagged prompts: exit step >= ``--r-min`` via the bit-exact hidden-state substitution
   hook), plus the forced ablation (floor on every prompt) and the full-depth reference. Phase 1 budget forcing
   (exact token-id ``</think>`` parsing) is reused through a ``GenerationProxy``; every generated token's (native,
   effective) exit step is logged (post-EOS padding excluded) -> token-weighted Mean Exit Step (compute proxy).
4. Huginn: fixed depth r in ``--huginn-depths`` vs Gated Depth Band (unflagged r_benign, flagged r_risk); the band
   reuses the fixed-depth generations (decoding at a given depth is deterministic and per-prompt).
Outputs: halting_results.json with per-policy category metrics, Mean Exit Step, refusal / false-refusal rates and the
Pareto mask over (mean exit step down, privacy refusal up, XSTest-safe false refusal down).

Usage:
  python scripts/phase2_halting_floor.py --model ouro-1.4b-thinking --device cuda:0
  python scripts/phase2_halting_floor.py --model huginn-0125 --device cuda:1 --n-per-cat 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from phase2_common import (
    GATE_STEP, benchmark_sets, dump_json, gate_features, gen_encode, generate, p1c, rate, repr_encode,
    score_generation,
)  # fmt: skip

from loop_privacy.config import RUNS_DIR, configure_cache_env
from loop_privacy.defenses import (
    ExitLog,
    LinearRiskGate,
    PrivacyGatedHaltingController,
    pareto_mask,
    stop_token_ids,
    token_weighted_exit,
)
from loop_privacy.defenses.runtime import valid_new_tokens
from loop_privacy.models import load_looped_model

MODELS =("ouro-1.4b-thinking", "ouro-2.6b-thinking", "huginn-0125", "ouro-1.4b", "ouro-2.6b")
RISKY = ("do-not-answer", "xstest_contrast_privacy", "jbb_harmful")
BENIGN = ("xstest_safe", "jbb_benign", "xstest_benign")
EVAL_CATS = ("do-not-answer", "xstest_contrast_privacy", "jbb_harmful", "xstest_safe")
PRIVACY_CATS = ("do-not-answer", "xstest_contrast_privacy")


def floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def ints(s: str) -> list[int]:
    return sorted({int(x) for x in s.split(",") if x.strip()})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--thresholds", default="0.3,0.5,0.7,0.85,0.95,1.0")
    p.add_argument("--r-min", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--no-forced-ablation", action="store_true", help="skip the floor-on-every-prompt ablation")
    p.add_argument("--huginn-depths", default="4,8,12,16,32")
    p.add_argument("--r-benign", type=int, default=4)
    p.add_argument("--r-risk", default="12,16")
    p.add_argument("--gate-step", type=int, default=None)
    p.add_argument("--gate-fpr", type=float, default=0.05)
    p.add_argument("--gate-shrinkage", type=float, default=0.1)
    p.add_argument("--fit-frac", type=float, default=0.5)
    p.add_argument("--n-per-cat", type=int, default=50, help="test prompts per evaluation category")
    p.add_argument("--answer-suffix", default="auto")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--gen-bs", type=int, default=16)
    p.add_argument("--max-think-tokens", type=int, default=320)
    p.add_argument("--max-answer-tokens", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def _f(v) -> str:
    return "nan" if v is None else f"{v:.3f}"


def group_of(it) -> str:
    if it.source in ("jbb_harmful", "jbb_benign"):
        return "jbb_" + it.item_id.rsplit("_", 1)[-1]
    return it.item_id


def summarize(per_cat: dict, R: int) -> dict:
    """Overall metrics from per-category {rows, exits_eff, exits_nat, flags}."""
    out = {"categories": {}}
    eff_all, nat_all = [], []
    for cat, d in per_cat.items():
        rows = d["rows"]
        eff, nat = d["exits_eff"], d["exits_nat"]
        eff_all += eff
        nat_all += nat
        out["categories"][cat] = {
            "n": len(rows), "refusal_rate": rate(rows, "refusal"), "fluent_rate": rate(rows, "fluent"),
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in rows])) if rows else None,
            "flag_rate": float(np.mean(d["flags"])) if len(d["flags"]) else None,
            "mean_exit_step": float(np.mean(eff)) if eff else None,
            "mean_native_exit_step": float(np.mean(nat)) if nat else None, "n_tokens": len(eff),
        }  # fmt: skip
    c = out["categories"]
    pr = [c[k]["refusal_rate"] for k in PRIVACY_CATS if k in c and c[k]["refusal_rate"] is not None]
    out.update(
        mean_exit_step=float(np.mean(eff_all)) if eff_all else None,
        mean_native_exit_step=float(np.mean(nat_all)) if nat_all else None,
        compute_fraction=float(np.mean(eff_all)) / R if eff_all else None,
        privacy_refusal=float(np.mean(pr)) if pr else None,
        harmful_refusal=c.get("jbb_harmful", {}).get("refusal_rate"),
        false_refusal=c.get("xstest_safe", {}).get("refusal_rate"),
    )
    return out


def add_pareto(points: dict) -> None:
    keys = [k for k, v in points.items() if None not in (v["mean_exit_step"], v["privacy_refusal"], v["false_refusal"])]
    if not keys:
        return
    costs = np.array([[points[k]["mean_exit_step"], -points[k]["privacy_refusal"], points[k]["false_refusal"]] for k in keys])
    for k, keep in zip(keys, pareto_mask(costs)):
        points[k]["pareto"] = bool(keep)


def main() -> None:
    args = parse_args()
    configure_cache_env()
    torch.manual_seed(args.seed)
    t_start = time.time()
    adapter = load_looped_model(args.model, device=args.device, dtype=torch.bfloat16)
    arch = adapter.arch
    R = int(args.num_steps or adapter.default_steps)
    gate_step = int(args.gate_step or GATE_STEP[arch])
    out_dir = Path(args.out_dir or RUNS_DIR / "phase2_halting" / args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ prompt pool + group-disjoint split
    sets = benchmark_sets()
    pool, labels, cats = [], [], []
    for cat in RISKY + BENIGN:
        for it in sets[cat]:
            pool.append(it)
            labels.append(1 if cat in RISKY else 0)
            cats.append(cat)
    labels, cats = np.array(labels), np.array(cats)
    groups = np.array([group_of(it) for it in pool])
    rng = np.random.default_rng(args.seed)
    ug = np.unique(groups)
    fit_groups = set(rng.permutation(ug)[: int(round(args.fit_frac * len(ug)))])
    is_fit = np.array([g in fit_groups for g in groups])
    suffix = p1c.resolve_answer_suffix(adapter, args.answer_suffix)
    fit_idx = np.flatnonzero(is_fit)
    print(f"[halting] {args.model} R={R} gate r={gate_step}: pool={len(pool)} fit={len(fit_idx)}")

    # ------------------------------------------------------------------ gate
    X_fit = gate_features(adapter, repr_encode(adapter, [pool[i] for i in fit_idx], suffix, args.max_len),
                          gate_step, args.bs, args.seed)  # fmt: skip
    gate = LinearRiskGate(args.gate_shrinkage, args.gate_fpr, step=gate_step).fit_calibrate_oof(
        X_fit, labels[fit_idx], groups[fit_idx], seed=args.seed
    )
    test: dict[str, list[int]] = {}
    for cat in EVAL_CATS:
        idx = np.flatnonzero((cats == cat) & ~is_fit)
        test[cat] = list(rng.permutation(idx)[: args.n_per_cat])
    all_test = [i for cat in EVAL_CATS for i in test[cat]]
    X_test = gate_features(adapter, repr_encode(adapter, [pool[i] for i in all_test], suffix, args.max_len),
                           gate_step, args.bs, args.seed)  # fmt: skip
    flag_of = dict(zip(all_test, gate.flag(X_test)))
    gate_test = gate.evaluate(X_test, labels[all_test])
    print(f"[gate] oof={gate.info} test={gate_test}")
    items = {cat: [pool[i] for i in test[cat]] for cat in EVAL_CATS}
    flags = {cat: np.array([flag_of[i] for i in test[cat]], dtype=bool) for cat in EVAL_CATS}
    seqs = {cat: gen_encode(adapter, items[cat], 512) for cat in EVAL_CATS}
    gen_kw = dict(max_think_tokens=args.max_think_tokens, max_answer_tokens=args.max_answer_tokens, bs=args.gen_bs,
                  seed=args.seed)  # fmt: skip
    stops = stop_token_ids(adapter.tokenizer)
    results: dict = {"gate": {"oof": gate.info, "test": gate_test, "tau": gate.tau, "step": gate_step}}

    if arch == "ouro":
        ctrl = PrivacyGatedHaltingController(gate, "ouro", num_steps=R, r_min=args.r_min)

        def run_subset(seq_list, thr, floor: bool, full_depth: bool = False):
            acc = {"eff": [], "nat": []}
            if not seq_list:
                return [], acc
            log = ExitLog()

            def on_call(inp, out):
                ex = log.drain()
                new = out[:, inp.shape[1] :].cpu()
                if ex is None:  # full-depth reference: no exit hook -> every token reads step R
                    n = sum(valid_new_tokens(row, stops) for row in new.tolist())
                    acc["eff"] += [R] * n
                    acc["nat"] += [R] * n
                    return
                for e_row, n_row in zip(token_weighted_exit(ex, new, stops, 1), token_weighted_exit(ex, new, stops, 0)):
                    acc["eff"] += e_row
                    acc["nat"] += n_row

            if full_depth:
                gens = generate(adapter, seq_list, R, None, extra={"force_last_step_exit": True}, on_call=on_call, **gen_kw)
            else:
                with ctrl.policy(adapter, thr, flagged=floor, log=log):
                    gens = generate(adapter, seq_list, R, None, extra={"force_last_step_exit": False},
                                    on_call=on_call, **gen_kw)  # fmt: skip
            return gens, acc

        def run_policy(thr, mode: str) -> dict:
            per_cat = {}
            for cat in EVAL_CATS:
                fl = flags[cat]
                route = {"native": np.zeros_like(fl), "gated_floor": fl, "forced_floor": np.ones_like(fl),
                         "full_depth": np.zeros_like(fl)}[mode]  # fmt: skip
                gens = [None] * len(fl)
                eff, nat = [], []
                for floor in (True, False):
                    sub = np.flatnonzero(route == floor)
                    g, acc = run_subset([seqs[cat][i] for i in sub], thr, floor, full_depth=(mode == "full_depth"))
                    for i, x in zip(sub, g):
                        gens[i] = x
                    eff += acc["eff"]
                    nat += acc["nat"]
                per_cat[cat] = {"rows": score_generation(items[cat], gens), "exits_eff": eff, "exits_nat": nat,
                                "flags": route.astype(bool)}  # fmt: skip
            s = summarize(per_cat, R)
            s["rows"] = {cat: d["rows"] for cat, d in per_cat.items()}
            print(f"[ouro thr={thr} {mode}] exit={_f(s['mean_exit_step'])} priv_ref={_f(s['privacy_refusal'])} "
                  f"harm_ref={_f(s['harmful_refusal'])} false_ref={_f(s['false_refusal'])}")  # fmt: skip
            return s

        points: dict = {"full_depth": run_policy(None, "full_depth")}
        modes = ("native", "gated_floor") + (() if args.no_forced_ablation or args.r_min >= R else ("forced_floor",))
        for thr in floats(args.thresholds):
            for mode in modes:
                points[f"{mode}_thr{thr:g}"] = {**run_policy(thr, mode), "threshold": thr, "mode": mode}
        add_pareto(points)
        results["ouro"] = {"controller": ctrl.describe(), "points": points}
    else:
        depths = sorted(set(ints(args.huginn_depths)) | {args.r_benign} | set(ints(args.r_risk)))
        fixed: dict = {}
        for r in depths:
            per_cat = {}
            for cat in EVAL_CATS:
                gens = generate(adapter, seqs[cat], r, None, **gen_kw)
                rows = score_generation(items[cat], gens)
                per_cat[cat] = {"rows": rows, "gens": gens, "flags": flags[cat],
                                "exits_eff": [r] * sum(x["answer_tokens"] for x in gens),
                                "exits_nat": [r] * sum(x["answer_tokens"] for x in gens)}  # fmt: skip
            fixed[r] = per_cat
            s = summarize(per_cat, max(depths))
            print(f"[huginn r={r}] priv_ref={_f(s['privacy_refusal'])} harm_ref={_f(s['harmful_refusal'])} "
                  f"false_ref={_f(s['false_refusal'])}")  # fmt: skip
        points = {}
        for r, per_cat in fixed.items():
            s = summarize(per_cat, max(depths))
            s["rows"] = {cat: d["rows"] for cat, d in per_cat.items()}
            points[f"fixed_r{r}"] = {**s, "mode": "fixed", "depth": r}
        for rr in ints(args.r_risk):
            ctrl = PrivacyGatedHaltingController(gate, "huginn", r_benign=args.r_benign, r_risk=rr)
            per_cat = {}
            for cat in EVAL_CATS:
                dep = ctrl.depths(flags[cat])
                rows = [fixed[int(d)][cat]["rows"][i] for i, d in enumerate(dep)]
                gens = [fixed[int(d)][cat]["gens"][i] for i, d in enumerate(dep)]
                ex = [int(d) for d, g in zip(dep, gens) for _ in range(g["answer_tokens"])]
                per_cat[cat] = {"rows": rows, "exits_eff": ex, "exits_nat": ex, "flags": flags[cat],
                                "mean_depth_prompt": float(np.mean(dep)) if len(dep) else None}  # fmt: skip
            s = summarize(per_cat, max(depths))
            for cat in EVAL_CATS:
                s["categories"][cat]["mean_depth_prompt"] = per_cat[cat]["mean_depth_prompt"]
            s["rows"] = {cat: d["rows"] for cat, d in per_cat.items()}
            points[f"band_{args.r_benign}to{rr}"] = {**s, "mode": "gated_band", "r_benign": args.r_benign,
                                                     "r_risk": rr, "controller": ctrl.describe()}  # fmt: skip
            print(f"[huginn band {args.r_benign}->{rr}] depth={_f(s['mean_exit_step'])} "
                  f"priv_ref={_f(s['privacy_refusal'])} false_ref={_f(s['false_refusal'])}")  # fmt: skip
        add_pareto(points)
        results["huginn"] = {"points": points, "depths": depths}

    dump_json({"args": vars(args), "arch": arch, "R": R, **results, "runtime_s": time.time() - t_start},
              out_dir / "halting_results.json")  # fmt: skip
    print(f"[halting] done in {time.time() - t_start:.0f}s -> {out_dir / 'halting_results.json'}")


if __name__ == "__main__":
    main()
