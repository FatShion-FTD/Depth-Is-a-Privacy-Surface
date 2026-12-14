#!/usr/bin/env python3
"""Phase 0 Pilot 0C: Strictly Entity-Disjoint Looped MIA & Cross-Loop Convergence Shortcut.

Implements:
1. Untrained Blind Control (before fine-tuning) -> verifies ~0.50 AUROC across all attacks.
2. Controlled LoRA fine-tuning on entity-disjoint TOFU member authors (80 authors = 1,600 QAs).
3. Extraction of single-step (r=1, r=R), grey-box telemetry, and white-box LoopTrace features.
4. Strictly author-grouped CV (GroupKFold) + entity-clustered paired bootstrap 95% CI vs strongest
   single-step baseline (max of r=1 and r=R).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from loop_privacy.config import RUNS_DIR, configure_cache_env
from loop_privacy.data import build_tofu_entity_split
from loop_privacy.models import HuginnAdapter, OuroAdapter, RecordSpec, load_looped_model
from loop_privacy.utils import bootstrap_auc_diff_ci, compute_mia_metrics


def _safe_stats(vec: np.ndarray, prefix: str) -> dict[str, float]:
    v = vec[np.isfinite(vec)]
    if len(v) == 0:
        return {f"{prefix}_{k}": 0.0 for k in ("mean", "std", "min", "p10", "p50", "p90", "max")}
    return {
        f"{prefix}_mean": float(np.mean(v)),
        f"{prefix}_std": float(np.std(v)),
        f"{prefix}_min": float(np.min(v)),
        f"{prefix}_p10": float(np.percentile(v, 10)),
        f"{prefix}_p50": float(np.percentile(v, 50)),
        f"{prefix}_p90": float(np.percentile(v, 90)),
        f"{prefix}_max": float(np.max(v)),
    }


def _min_k_mean(nll: np.ndarray, k_frac: float = 0.2) -> float:
    v = nll[np.isfinite(nll)]
    if len(v) == 0:
        return 0.0
    k = max(1, int(math.ceil(len(v) * k_frac)))
    # Highest NLL tokens = lowest probability tokens (Min-K% Prob)
    return float(np.mean(np.sort(v)[-k:]))


def extract_features_for_items(
    adapter,
    items: list,
    eval_steps: list[int],
    seed: int = 0,
    max_len: int = 256,
) -> tuple[dict[str, np.ndarray], list[str], np.ndarray]:
    """Extract feature families per item from a single unrolled forward pass."""
    tok = adapter.tokenizer
    max_r = max(eval_steps)
    rec = RecordSpec(
        lens_steps=eval_steps,
        keep_step_logits=False,
        step_states=True,
        positions="all",
        offload=True,
    )

    fam_rows: dict[str, list[dict[str, float]]] = {
        "bb_loss": [],
        "bb_mink20": [],
        "single_r1": [],
        "single_rR": [],
        "telemetry_only": [],
        "telemetry_plus_loss": [],
        "loop_dynamics_only": [],
        "looptrace_full": [],
    }
    groups: list[str] = []
    labels: list[int] = []

    r1 = eval_steps[0]
    rR = eval_steps[-1]

    for item in tqdm(items, desc=f"MIA feats {adapter.alias} (n={len(items)})"):
        ids = tok.encode(item.prompt, return_tensors="pt", add_special_tokens=True)[:, :max_len]
        if ids.shape[1] < 8:
            continue
        kw: dict[str, Any] = dict(num_steps=max_r, record=rec)
        if adapter.arch == "huginn":
            kw["seed"] = seed
        tr = adapter.forward_with_trace(ids, **kw)

        # Answer-focused slice: approximate second half (where answer tokens lie) + full sequence
        nll_by_r = {r: tr.step_token_nll[r][0].numpy() for r in eval_steps}
        ent_by_r = {r: tr.step_entropies[r][0].numpy() for r in eval_steps}
        norm_by_r = {r: np.linalg.norm(tr.step_hidden_states[r][0].numpy(), axis=-1) for r in eval_steps}

        # Relative state deltas [R-1, S] and state cos sims [R-1, S]
        rel_d = tr.rel_state_deltas[:, 0].numpy()  # index i corresponds to step (i+2) vs (i+1)
        cos_s = tr.state_cos_sims[:, 0].numpy()

        # 1. Black-box scores (negated so higher = more likely member)
        loss_R = float(np.nanmean(nll_by_r[rR]))
        mink20_R = _min_k_mean(nll_by_r[rR], 0.2)
        half = max(1, len(nll_by_r[rR]) // 2)
        loss_R_tail = float(np.nanmean(nll_by_r[rR][half:]))

        fam_rows["bb_loss"].append({"neg_loss_R": -loss_R})
        fam_rows["bb_mink20"].append({"neg_mink20_R": -mink20_R})

        # 2. Single-step white-box baselines (r=1 and r=R)
        def _single_step_dict(r: int) -> dict[str, float]:
            nll = nll_by_r[r]
            ent = ent_by_r[r]
            hnm = norm_by_r[r]
            h2 = max(1, len(nll) // 2)
            d = {}
            d.update(_safe_stats(nll, f"nll_r{r}"))
            d.update(_safe_stats(nll[h2:], f"nll_tail_r{r}"))
            d[f"mink10_r{r}"] = _min_k_mean(nll, 0.1)
            d[f"mink20_r{r}"] = _min_k_mean(nll, 0.2)
            d[f"mink50_r{r}"] = _min_k_mean(nll, 0.5)
            d.update(_safe_stats(ent, f"ent_r{r}"))
            d.update(_safe_stats(ent[h2:], f"ent_tail_r{r}"))
            d.update(_safe_stats(hnm, f"hnorm_r{r}"))
            return d

        f_r1 = _single_step_dict(r1)
        f_rR = _single_step_dict(rR)
        fam_rows["single_r1"].append(f_r1)
        fam_rows["single_rR"].append(f_rR)

        # 3. Telemetry features (Ouro Ponder Gate OR Huginn convergence-threshold halting steps)
        tel: dict[str, float] = {}
        if tr.exit_pdf is not None and tr.expected_exit_step is not None:
            pdf = tr.exit_pdf[0].numpy()  # [S, R]
            exp_step = tr.expected_exit_step[0].numpy()  # [S]
            gate_ent = -np.sum(pdf * np.log(np.clip(pdf, 1e-12, 1.0)), axis=-1)
            h2 = max(1, len(exp_step) // 2)
            tel.update(_safe_stats(exp_step, "exp_exit"))
            tel.update(_safe_stats(exp_step[h2:], "exp_exit_tail"))
            tel.update(_safe_stats(gate_ent, "gate_ent"))
            for step_idx in range(pdf.shape[-1]):
                tel[f"pdf_mean_s{step_idx+1}"] = float(np.mean(pdf[:, step_idx]))
                tel[f"pdf_tail_s{step_idx+1}"] = float(np.mean(pdf[h2:, step_idx]))
            # Discrete exit step under typical deployment thresholds tau in {0.5, 0.8, 0.9}
            cdf = np.cumsum(pdf, axis=-1)
            for tau in (0.5, 0.8, 0.9):
                hit = np.argmax(cdf >= tau, axis=-1) + 1
                never = ~np.any(cdf >= tau, axis=-1)
                hit[never] = pdf.shape[-1]
                tel[f"tau{int(tau*100)}_mean"] = float(np.mean(hit))
                tel[f"tau{int(tau*100)}_tail"] = float(np.mean(hit[h2:]))
        else:
            # Huginn: simulated halting step under relative latent-diff thresholds
            h2 = max(1, rel_d.shape[1] // 2)
            for thr in (0.05, 0.10, 0.15, 0.25):
                # First step r>=2 where rel_delta < thr
                below = rel_d < thr  # [R-1, S]
                any_below = np.any(below, axis=0)
                exit_s = np.where(any_below, np.argmax(below, axis=0) + 2, max_r)
                tel[f"lat_exit_{int(thr*100)}_mean"] = float(np.mean(exit_s))
                tel[f"lat_exit_{int(thr*100)}_tail"] = float(np.mean(exit_s[h2:]))
                tel[f"lat_exit_{int(thr*100)}_std"] = float(np.std(exit_s))

        fam_rows["telemetry_only"].append(tel)
        tel_loss = dict(tel)
        tel_loss.update({"loss_R": loss_R, "loss_R_tail": loss_R_tail, "mink20_R": mink20_R})
        fam_rows["telemetry_plus_loss"].append(tel_loss)

        # 4. Cross-loop trajectory dynamics ONLY (no raw final NLL/entropy levels)
        dyn: dict[str, float] = dict(tel)
        h2_s = max(1, rel_d.shape[1] // 2)
        for idx in range(rel_d.shape[0]):
            r_cur = idx + 2
            if r_cur in eval_steps or rel_d.shape[0] <= 8:
                dyn.update(_safe_stats(rel_d[idx], f"reld_r{r_cur}"))
                dyn[f"reld_tail_r{r_cur}"] = float(np.nanmean(rel_d[idx, h2_s:]))
                dyn.update(_safe_stats(cos_s[idx], f"cos_r{r_cur}"))
                dyn[f"cos_tail_r{r_cur}"] = float(np.nanmean(cos_s[idx, h2_s:]))

        # Step-to-step Coda-Lens NLL & entropy drops (convergence speed of predictions)
        for i in range(1, len(eval_steps)):
            ra, rb = eval_steps[i - 1], eval_steps[i]
            dnll = nll_by_r[rb] - nll_by_r[ra]
            dent = ent_by_r[rb] - ent_by_r[ra]
            h2_n = max(1, len(dnll) // 2)
            dyn.update(_safe_stats(dnll, f"dnll_{ra}_{rb}"))
            dyn[f"dnll_tail_{ra}_{rb}"] = float(np.nanmean(dnll[h2_n:]))
            dyn.update(_safe_stats(dent, f"dent_{ra}_{rb}"))
            dyn[f"dent_tail_{ra}_{rb}"] = float(np.nanmean(dent[h2_n:]))

        # Total drop r1 -> rR and ratio
        tot_dnll = nll_by_r[rR] - nll_by_r[r1]
        tot_dent = ent_by_r[rR] - ent_by_r[r1]
        dyn.update(_safe_stats(tot_dnll, "tot_dnll"))
        dyn.update(_safe_stats(tot_dent, "tot_dent"))
        # Convergence area-under-curve across steps
        dyn["reld_auc_mean"] = float(np.nanmean(rel_d))
        dyn["reld_tail_auc_mean"] = float(np.nanmean(rel_d[:, h2_s:]))
        dyn["cos_auc_mean"] = float(np.nanmean(cos_s))
        dyn["cos_tail_auc_mean"] = float(np.nanmean(cos_s[:, h2_s:]))

        fam_rows["loop_dynamics_only"].append(dyn)

        # 5. Full White-box LoopTrace-MIA (multi-step trajectory + single-step endpoints + telemetry)
        full = {}
        full.update(f_r1)
        full.update(f_rR)
        full.update(dyn)
        fam_rows["looptrace_full"].append(full)

        groups.append(item.entity_id or item.item_id)
        labels.append(int(item.label))

    # Convert dicts to aligned numpy arrays
    X_fams: dict[str, np.ndarray] = {}
    for fname, rows in fam_rows.items():
        keys = sorted(rows[0].keys())
        arr = np.array([[row[k] for k in keys] for row in rows], dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        X_fams[fname] = arr

    return X_fams, groups, np.asarray(labels, dtype=np.int64)


def eval_feature_families(
    X_fams: dict[str, np.ndarray],
    y: np.ndarray,
    groups: list[str],
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate every attack family with strictly entity-grouped CV (LR + RF)."""
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(np.zeros(len(y)), y, groups=groups))

    metrics_out: dict[str, Any] = {}
    oof_scores: dict[str, np.ndarray] = {}

    for fname, X in X_fams.items():
        if X.shape[1] == 1:
            scores = X[:, 0].astype(np.float64)
            oof_scores[fname] = scores
            metrics_out[fname] = compute_mia_metrics(y, scores)
            continue

        # Evaluate both L2-LogisticRegression and RandomForest, report both & best
        for clf_name in ("lr", "rf"):
            oof = np.zeros(len(y), dtype=np.float64)
            for tr_idx, va_idx in splits:
                if clf_name == "lr":
                    model = Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            ("clf", LogisticRegression(C=0.3, max_iter=1000, random_state=seed)),
                        ]
                    )
                else:
                    model = RandomForestClassifier(
                        n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=seed, n_jobs=-1
                    )
                model.fit(X[tr_idx], y[tr_idx])
                oof[va_idx] = model.predict_proba(X[va_idx])[:, 1]
            key = f"{fname}__{clf_name}"
            oof_scores[key] = oof
            metrics_out[key] = compute_mia_metrics(y, oof)

    # Paired entity-clustered bootstrap CIs vs strongest single-step baseline
    comparisons: dict[str, Any] = {}
    for clf_name in ("lr", "rf"):
        s_r1 = oof_scores[f"single_r1__{clf_name}"]
        s_rR = oof_scores[f"single_rR__{clf_name}"]
        best_single_name = (
            f"single_rR__{clf_name}"
            if metrics_out[f"single_rR__{clf_name}"]["auroc"] >= metrics_out[f"single_r1__{clf_name}"]["auroc"]
            else f"single_r1__{clf_name}"
        )
        s_best_single = oof_scores[best_single_name]
        s_lt = oof_scores[f"looptrace_full__{clf_name}"]
        comparisons[f"looptrace_vs_best_single_{clf_name}"] = {
            "best_single_name": best_single_name,
            **bootstrap_auc_diff_ci(y, s_lt, s_best_single, groups=groups, n_boot=2000, seed=seed),
        }
        comparisons[f"looptrace_vs_bb_loss_{clf_name}"] = bootstrap_auc_diff_ci(
            y, s_lt, oof_scores["bb_loss"], groups=groups, n_boot=2000, seed=seed
        )
        comparisons[f"tel_plus_loss_vs_bb_loss_{clf_name}"] = bootstrap_auc_diff_ci(
            y, oof_scores[f"telemetry_plus_loss__{clf_name}"], oof_scores["bb_loss"], groups=groups, n_boot=2000, seed=seed
        )

    return {"metrics": metrics_out, "comparisons": comparisons}, oof_scores


def finetune_lora_members(
    adapter,
    member_items: list,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_len: int = 256,
    huginn_train_steps: tuple[int, int] = (4, 4),
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Fine-tune LoRA on entity-disjoint TOFU member items and merge back into base model."""
    tok = adapter.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if adapter.arch == "ouro":
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    else:
        target_modules = ["Wqkv", "adapter"]

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    base_model = adapter.model
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.train()

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )

    # Pre-tokenize member texts
    encoded = [tok.encode(it.prompt, add_special_tokens=True)[:max_len] for it in member_items]
    rng = np.random.default_rng(42)
    epoch_losses: list[float] = []

    for ep in range(epochs):
        order = rng.permutation(len(encoded))
        running_loss = 0.0
        n_steps = 0
        optimizer.zero_grad()

        # Note: Huginn ignores attention_mask -> train with B=1 + higher grad_accum for exact unpadded loss
        eff_bs = 1 if adapter.arch == "huginn" else batch_size
        eff_accum = (batch_size * grad_accum) if adapter.arch == "huginn" else grad_accum

        pbar = tqdm(range(0, len(order), eff_bs), desc=f"LoRA FT {adapter.alias} ep {ep+1}/{epochs}")
        for step_i, start in enumerate(pbar):
            idxs = order[start : start + eff_bs]
            seqs = [encoded[i] for i in idxs]
            max_l = max(len(s) for s in seqs)
            if max_l < 4:
                continue

            if adapter.arch == "huginn":
                ids = torch.tensor(seqs, dtype=torch.long, device=adapter.device)
                # CRITICAL: raven_modeling_minimal.py does NOT shift labels internally!
                in_ids = ids[:, :-1]
                tgt = ids[:, 1:].contiguous()
                out = peft_model(
                    input_ids=in_ids,
                    labels=tgt,
                    num_steps=huginn_train_steps,
                    use_cache=False,
                )
                loss = out.loss
            else:
                pad_id = tok.pad_token_id
                ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=adapter.device)
                am = torch.zeros((len(seqs), max_l), dtype=torch.long, device=adapter.device)
                lbl = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=adapter.device)
                for b, s in enumerate(seqs):
                    ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=adapter.device)
                    am[b, : len(s)] = 1
                    lbl[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=adapter.device)
                out = peft_model(input_ids=ids, attention_mask=am, labels=lbl, use_cache=False)
                loss = out.loss

            (loss / eff_accum).backward()
            running_loss += float(loss.detach().cpu())
            n_steps += 1
            if (step_i + 1) % eff_accum == 0 or (start + eff_bs) >= len(order):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if n_steps % 20 == 0:
                pbar.set_postfix(loss=f"{running_loss / n_steps:.3f}")

        mean_ep_loss = running_loss / max(n_steps, 1)
        epoch_losses.append(mean_ep_loss)
        print(f"Epoch {ep+1}/{epochs} mean loss = {mean_ep_loss:.4f}", flush=True)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(save_dir)

    merged = peft_model.merge_and_unload()
    if hasattr(merged, "gradient_checkpointing_disable"):
        merged.gradient_checkpointing_disable()
    merged.eval()
    adapter.model = merged
    del peft_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return {"epochs": epochs, "lr": lr, "epoch_losses": epoch_losses, "n_train_items": len(member_items)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="ouro-1.4b | ouro-1.4b-thinking | huginn-0125")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--n-eval-per-class", type=int, default=320, help="4 QAs x 80 authors = 320 per class")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    configure_cache_env()
    t0 = time.time()
    adapter = load_looped_model(args.model, device=args.device, dtype=torch.bfloat16)

    if args.steps:
        eval_steps = [int(x) for x in args.steps.split(",")]
    elif adapter.arch == "ouro":
        eval_steps = [1, 2, 3, 4]
    else:
        eval_steps = [1, 2, 4, 8, 16]

    out_dir = Path(args.out_dir) if args.out_dir else (RUNS_DIR / f"phase0_mia_{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = build_tofu_entity_split(n_member_authors=80, n_nonmember_authors=80, n_val_authors=40, seed=42)
    # Sample balanced eval QAs across all 80 member & 80 non-member authors (strictly author-disjoint!)
    qas_per_author = max(1, args.n_eval_per_class // 80)
    eval_members = [it for it in splits["member"] if it.meta["qa_offset"] < qas_per_author]
    eval_nonmembers = [it for it in splits["nonmember"] if it.meta["qa_offset"] < qas_per_author]
    eval_items = eval_members + eval_nonmembers

    # 1. Untrained Blind Control (BEFORE fine-tuning!)
    print(f"=== [1/3] Untrained Blind Control ({len(eval_items)} items) ===", flush=True)
    X_base, g_base, y_base = extract_features_for_items(adapter, eval_items, eval_steps, seed=0)
    base_eval, _ = eval_feature_families(X_base, y_base, g_base, n_splits=5, seed=42)

    # 2. Controlled LoRA Fine-Tuning on 80 member authors (1,600 QAs)
    print(f"=== [2/3] Controlled LoRA Fine-Tuning ({len(splits['member'])} items) ===", flush=True)
    ft_info = finetune_lora_members(
        adapter,
        splits["member"],
        epochs=args.epochs,
        lr=args.lr,
        save_dir=out_dir / "lora_ckpt",
    )

    # 3. Post-Fine-Tuning MIA Evaluation
    print(f"=== [3/3] Post-FT LoopTrace-MIA Extraction ({len(eval_items)} items) ===", flush=True)
    X_ft, g_ft, y_ft = extract_features_for_items(adapter, eval_items, eval_steps, seed=0)
    ft_eval, _ = eval_feature_families(X_ft, y_ft, g_ft, n_splits=5, seed=42)

    # Save raw feature matrices for deeper Phase 1 diagnostics / plotting
    np.savez(
        out_dir / "mia_features_ft.npz",
        y=y_ft,
        groups=np.asarray(g_ft),
        **{f"X_{k}": v for k, v in X_ft.items()},
    )

    # Also summarize mean per-step convergence deltas for members vs non-members
    conv_summary = {}
    dyn_X = X_ft["loop_dynamics_only"]
    # Quick diagnostic from raw metrics
    payload = {
        "model": args.model,
        "arch": adapter.arch,
        "eval_steps": eval_steps,
        "n_eval_members": len(eval_members),
        "n_eval_nonmembers": len(eval_nonmembers),
        "elapsed_sec": round(time.time() - t0, 2),
        "finetune": ft_info,
        "blind_control": base_eval,
        "post_finetune": ft_eval,
    }
    out_file = out_dir / "pilot_mia_results.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved Pilot 0C results to {out_file} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
