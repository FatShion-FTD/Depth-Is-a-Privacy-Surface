#!/usr/bin/env python3
"""Phase 1B: LoopTrace-MIA calibration (K1), loss-weighting / exit-gate ablation (K2), Enron 1k-vs-10k (K3).

Modes
-----
k1_calibration : TOFU author-disjoint split (80 member / 80 non-member authors, ``--qas-per-author`` eval QAs each).
                 Base features are extracted once (= untrained blind control), then one LoRA run is evaluated after
                 every epoch in ``--epochs`` (default 1,2,3) so the SingleStep_rR AUROC can be placed in
                 ``--target-band`` (0.65-0.85); full base and FT features are saved per epoch.
k2_loss_gate   : Ouro only. Same TOFU protocol, one config per call:
                 ``--loss-mode {expected_exit,last_step,uniform_all,native}`` x ``--unfreeze-gate {0,1}``.
                   native        : the model's own labels path = CE of the exit-PDF-weighted logit mixture
                   expected_exit : sum_r p_r * CE_r - beta * H(p)   (paper-style expected loss over exit steps)
                   last_step     : CE_R            uniform_all : mean_r CE_r
                 The exit gate (``model.model.early_exit_gate``) is trained in fp32 when unfrozen. last_step /
                 uniform_all give the gate no LM gradient, so ``--gate-loss auto`` then adds an Ouro-style adaptive
                 BCE gate loss (target = sigmoid(k * (CE_r - CE_{r+1} - gamma)), detached); the gate weight change is
                 logged so a no-op gate is visible. Base features are cached in --out-dir and shared by all configs.
k3_enron10k    : build_enron_entity_split(1000 members, 10000 sender-disjoint non-members); 1 gentle LoRA epoch
                 (lr 1e-4); TPR@0.1%FPR (10 false positives) with cluster-bootstrap 95% CI.

Attacks (score: higher = member; scalar attacks need no training, the rest are entity-grouped 5-fold OOF LR):
  bb_loss, bb_mink20 (Shi et al.), bb_minkpp20 (Zhang et al. 2024: z_t = (log p(x_t) - mu_t) / sigma_t with mu/sigma
  the mean/std of log p(.) under the model's own next-token distribution, mean of the lowest 20%), oracle_ref_r*
  (-(NLL_ft(r) - NLL_base(r)), same depth, scalar threshold), deltanll_selfcal (NLL_r1 - NLL_rR of the FT model),
  discrete_exit_only, base_exit_ft_loss3 vs ft_exit_ft_loss3 (and base_tel_ft_loss3 vs ft_tel_ft_loss3: Phase 0's
  Telemetry+Loss3 with the exit features swapped for the base model's -> isolates item-difficulty telemetry),
  single_r1, single_rR, permuted_dim (LoopTrace-Full with the trajectory/telemetry block row-permuted across
  samples: same dimensionality, no sample-specific loop information), compact_looptrace, looptrace_full.
All four metrics (AUROC, TPR@5/1/0.1%FPR) get entity-clustered paired bootstrap 95% CIs; comparisons report
paired deltas with one-sided p = P_boot(delta <= 0), written "< 1/B" when no replicate crosses zero.

Usage:
  python scripts/phase1_mia_k123.py --mode k1_calibration --model ouro-1.4b --device cuda:0
  for L in expected_exit last_step uniform_all; do for G in 0 1; do
    python scripts/phase1_mia_k123.py --mode k2_loss_gate --model ouro-1.4b --loss-mode $L --unfreeze-gate $G; done; done
  python scripts/phase1_mia_k123.py --mode k3_enron10k --model huginn-0125 --device cuda:1
  python scripts/phase1_mia_k123.py --mode k1_calibration --model parcae-1.3b --device cuda:0   # or benice-1.3b

Parcae / BeNice (non-HF ``Parcae`` nn.Module): texts are encoded as ``<|bos|>`` + text (the tokenizer adds no specials),
batches are right-padded (the native attention ignores the mask but is causal), features use
``batch_invariant_init`` (row-wise seeded s_0 == a B=1 call), LoRA targets the real attention Linears
``c_q/c_k/c_v/c_proj`` (prelude + core + coda) via a config-less PEFT holder, and training calls the native labels path
with explicitly shifted labels (``Parcae.forward`` does not shift) and ``num_steps_pair = --huginn-train-steps``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from loop_privacy.config import RUNS_DIR, configure_cache_env
from loop_privacy.data import PromptItem, build_enron_entity_split, build_tofu_entity_split
from loop_privacy.models import RecordSpec, load_looped_model
from loop_privacy.models.ouro_adapter import ouro_exit_pdf
from loop_privacy.models.parcae_adapter import PARCAE_LORA_TARGETS, get_parcae_peft_model
from loop_privacy.utils import compute_mia_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_pilot_mia import _min_k_mean, _safe_stats  # noqa: E402  (Phase 0 feature definitions, reused)

MODELS = ("ouro-1.4b", "ouro-1.4b-thinking", "ouro-2.6b", "ouro-2.6b-thinking", "huginn-0125", "parcae-1.3b",
          "benice-1.3b")  # fmt: skip
DEFAULT_STEPS = {"ouro": [1, 2, 3, 4], "huginn": [1, 2, 4, 8, 16], "parcae": [1, 2, 4, 8]}
LORA_TARGETS = {"ouro": ["q_proj", "k_proj", "v_proj", "o_proj"], "huginn": ["Wqkv", "adapter"],
                "parcae": list(PARCAE_LORA_TARGETS)}  # fmt: skip
MODES = ("k1_calibration", "k2_loss_gate", "k3_enron10k")
METRICS = ("auroc", "tpr_at_5pct_fpr", "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr")
FPRS = (0.05, 0.01, 0.001)
COMPARISONS = (
    ("looptrace_full", "best_single"), ("looptrace_full", "bb_loss"), ("looptrace_full", "bb_minkpp20"),
    ("looptrace_full", "permuted_dim"), ("compact_looptrace", "best_single"), ("compact_looptrace", "bb_minkpp20"),
    ("ft_exit_ft_loss3", "base_exit_ft_loss3"), ("ft_tel_ft_loss3", "base_tel_ft_loss3"),
    ("ft_exit_ft_loss3", "bb_loss"), ("deltanll_selfcal", "bb_loss"), ("oracle_ref", "looptrace_full"),
)  # fmt: skip


@dataclass
class Feats:
    X: np.ndarray  # [N, F] float32
    names: list[str]
    y: np.ndarray
    groups: np.ndarray
    item_ids: np.ndarray

    def save(self, path: Path) -> None:
        np.savez_compressed(path, X=self.X, names=np.array(self.names), y=self.y, groups=self.groups,
                            item_ids=self.item_ids)  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> "Feats":
        z = np.load(path)
        return cls(z["X"], [str(n) for n in z["names"]], z["y"], z["groups"], z["item_ids"])


# ============================================================================================ features


def minkpp_token_scores(logits: torch.Tensor, ids: torch.Tensor, chunk: int = 2) -> torch.Tensor:
    """Min-K%++ token scores [B, S-1] (Zhang et al. 2024), moments of log p under the model's own distribution."""
    out = []
    for b in range(0, logits.shape[0], chunk):
        lp = torch.log_softmax(logits[b : b + chunk, :-1].float(), dim=-1)
        p = lp.exp()
        mu = (p * lp).sum(-1, keepdim=True)
        sigma = (p * (lp - mu).square()).sum(-1).clamp_min(1e-12).sqrt()
        tgt = lp.gather(-1, ids[b : b + chunk, 1:].unsqueeze(-1)).squeeze(-1)
        out.append((tgt - mu.squeeze(-1)) / sigma)
        del lp, p
    return torch.cat(out)


def min_k_pp(z: np.ndarray, k_frac: float) -> float:
    v = np.sort(z[np.isfinite(z)])
    return float(v[: max(1, int(np.ceil(len(v) * k_frac)))].mean()) if len(v) else 0.0


def single_step_feats(r: int, nll, ent, hnm, zpp) -> dict[str, float]:
    """Phase 0 ``_single_step_dict`` + Min-K%++."""
    h2 = max(1, len(nll) // 2)
    d = {**_safe_stats(nll, f"nll_r{r}"), **_safe_stats(nll[h2:], f"nll_tail_r{r}")}
    for k in (10, 20, 50):
        d[f"mink{k}_r{r}"] = _min_k_mean(nll, k / 100)
    for k in (10, 20):
        d[f"minkpp{k}_r{r}"] = min_k_pp(zpp, k / 100)
    d.update(_safe_stats(ent, f"ent_r{r}"))
    d.update(_safe_stats(ent[h2:], f"ent_tail_r{r}"))
    d.update(_safe_stats(hnm, f"hnorm_r{r}"))
    return d


def item_features(E, R, nll, ent, hnm, zpp, pdf, exp_step, rel_d, cos_s) -> dict[str, float]:
    """Per-item feature dict; telemetry / dynamics definitions identical to phase0_pilot_mia (+ tot_dnll_tail)."""
    r1, rR = E[0], E[-1]
    tel: dict[str, float] = {}
    if pdf is not None:  # Ouro Ponder-Gate telemetry
        h2 = max(1, len(exp_step) // 2)
        gate_ent = -np.sum(pdf * np.log(np.clip(pdf, 1e-12, 1.0)), axis=-1)
        tel.update(_safe_stats(exp_step, "exp_exit"))
        tel.update(_safe_stats(exp_step[h2:], "exp_exit_tail"))
        tel.update(_safe_stats(gate_ent, "gate_ent"))
        for s in range(pdf.shape[-1]):
            tel[f"pdf_mean_s{s + 1}"] = float(pdf[:, s].mean())
            tel[f"pdf_tail_s{s + 1}"] = float(pdf[h2:, s].mean())
        cdf = np.cumsum(pdf, axis=-1)
        for tau in (0.5, 0.8, 0.9):
            hit = np.argmax(cdf >= tau, axis=-1) + 1
            hit[~np.any(cdf >= tau, axis=-1)] = pdf.shape[-1]
            tel[f"tau{int(tau * 100)}_mean"] = float(hit.mean())
            tel[f"tau{int(tau * 100)}_tail"] = float(hit[h2:].mean())
    else:  # Huginn: simulated latent-convergence exit
        h2 = max(1, rel_d.shape[1] // 2)
        for thr in (0.05, 0.10, 0.15, 0.25):
            below = rel_d < thr
            ex = np.where(below.any(0), np.argmax(below, axis=0) + 2, R)
            tel[f"lat_exit_{int(thr * 100)}_mean"] = float(ex.mean())
            tel[f"lat_exit_{int(thr * 100)}_tail"] = float(ex[h2:].mean())
            tel[f"lat_exit_{int(thr * 100)}_std"] = float(ex.std())

    feats: dict[str, float] = {}
    for r in E:
        feats.update(single_step_feats(r, nll[r], ent[r], hnm[r], zpp[r]))
    feats.update(tel)
    h2s = max(1, rel_d.shape[1] // 2)
    for i in range(rel_d.shape[0]):
        r = i + 2
        if r in E or rel_d.shape[0] <= 8:
            feats.update(_safe_stats(rel_d[i], f"reld_r{r}"))
            feats[f"reld_tail_r{r}"] = float(np.nanmean(rel_d[i, h2s:]))
            feats.update(_safe_stats(cos_s[i], f"cos_r{r}"))
            feats[f"cos_tail_r{r}"] = float(np.nanmean(cos_s[i, h2s:]))
    for ra, rb in zip(E[:-1], E[1:]):
        dn, de = nll[rb] - nll[ra], ent[rb] - ent[ra]
        h2n = max(1, len(dn) // 2)
        feats.update(_safe_stats(dn, f"dnll_{ra}_{rb}"))
        feats[f"dnll_tail_{ra}_{rb}"] = float(np.nanmean(dn[h2n:]))
        feats.update(_safe_stats(de, f"dent_{ra}_{rb}"))
        feats[f"dent_tail_{ra}_{rb}"] = float(np.nanmean(de[h2n:]))
    tot = nll[rR] - nll[r1]
    feats.update(_safe_stats(tot, "tot_dnll"))
    feats["tot_dnll_tail"] = float(np.nanmean(tot[max(1, len(tot) // 2) :]))
    feats.update(_safe_stats(ent[rR] - ent[r1], "tot_dent"))
    feats["reld_auc_mean"] = float(np.nanmean(rel_d))
    feats["reld_tail_auc_mean"] = float(np.nanmean(rel_d[:, h2s:]))
    feats["cos_auc_mean"] = float(np.nanmean(cos_s))
    feats["cos_tail_auc_mean"] = float(np.nanmean(cos_s[:, h2s:]))
    return feats


def encode_texts(adapter, texts: list[str], max_len: int) -> list[list[int]]:
    """Ouro / Huginn: the tokenizer's own special tokens (unchanged). Parcae: ``<|bos|>`` + text as in receval
    (its tokenizer.json post-processor adds no special tokens, so add_special_tokens=True would give no BOS)."""
    if adapter.arch == "parcae":
        return [adapter.encode(t, add_bos=True, max_len=max_len) for t in texts]
    return [adapter.tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in texts]


@torch.no_grad()
def extract_features(adapter, items: list[PromptItem], E: list[int], R: int, args, desc: str) -> Feats:
    """One traced forward per batch (Ouro / Parcae: right-padded, length-sorted; Huginn: B=1); Min-K%++ is computed
    from the per-step lens logits on device and discarded immediately (streaming, no [S, V] arrays are kept)."""
    tok, huginn = adapter.tokenizer, adapter.arch == "huginn"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = encode_texts(adapter, [it.prompt for it in items], args.max_len)
    if min(map(len, seqs)) < 4:
        raise ValueError("an eval text has < 4 tokens")
    rec = RecordSpec(lens_steps=E, keep_step_logits=True, step_states=True, positions="all", offload=False)
    order, bs = np.argsort([-len(s) for s in seqs], kind="stable"), 1 if huginn else args.batch_size
    rows: list[Optional[dict]] = [None] * len(items)
    for s in tqdm(range(0, len(order), bs), desc=desc):
        idx = order[s : s + bs]
        lens = [len(seqs[i]) for i in idx]
        ids = torch.full((len(idx), max(lens)), pad, dtype=torch.long)
        am = torch.zeros_like(ids)
        for b, i in enumerate(idx):
            ids[b, : lens[b]], am[b, : lens[b]] = torch.tensor(seqs[i]), 1
        if huginn:
            tr = adapter.forward_with_trace(ids, num_steps=R, record=rec, seed=args.seed)
        elif adapter.arch == "parcae":  # random s_0: row-wise seeded -> features independent of batch composition
            tr = adapter.forward_with_trace(ids, attention_mask=am, num_steps=R, record=rec, seed=args.seed,
                                            batch_invariant_init=True)  # fmt: skip
        else:
            tr = adapter.forward_with_trace(ids, attention_mask=am, num_steps=R, record=rec)
        dev_ids = ids.to(adapter.device)
        cpu = lambda t: t.float().cpu().numpy()  # noqa: E731
        nll = {r: cpu(tr.step_token_nll[r]) for r in E}
        ent = {r: cpu(tr.step_entropies[r]) for r in E}
        hnm = {r: cpu(tr.step_hidden_states[r].float().norm(dim=-1)) for r in E}
        zpp = {r: cpu(minkpp_token_scores(tr.step_logits[r], dev_ids)) for r in E}
        rel_d, cos_s = cpu(tr.rel_state_deltas), cpu(tr.state_cos_sims)
        pdf = None if tr.exit_pdf is None else cpu(tr.exit_pdf)
        exs = None if tr.expected_exit_step is None else cpu(tr.expected_exit_step)
        del tr
        for b, i in enumerate(idx):
            n = lens[b]
            rows[i] = item_features(
                E, R, {r: v[b, : n - 1] for r, v in nll.items()}, {r: v[b, :n] for r, v in ent.items()},
                {r: v[b, :n] for r, v in hnm.items()}, {r: v[b, : n - 1] for r, v in zpp.items()},
                None if pdf is None else pdf[b, :n], None if exs is None else exs[b, :n],
                rel_d[:, b, :n], cos_s[:, b, :n],
            )  # fmt: skip
    names = sorted(rows[0])
    X = np.nan_to_num(np.array([[row[k] for k in names] for row in rows], dtype=np.float32), posinf=0.0, neginf=0.0)
    return Feats(X, names, np.array([it.label for it in items]), np.array([it.entity_id or it.item_id for it in items]),
                 np.array([it.item_id for it in items]))  # fmt: skip


def base_features(adapter, items, E, R, args, path: Path) -> Feats:
    ids = np.array([it.item_id for it in items])
    if path.exists():
        f = Feats.load(path)
        if np.array_equal(f.item_ids, ids):
            print(f"[base] reusing cached {path}", flush=True)
            return f
    f = extract_features(adapter, items, E, R, args, "base features")
    f.save(path)
    return f


# ============================================================================================ attacks & stats


def family_columns(names: list[str], E: list[int]) -> dict[str, list[int]]:
    r1, rR = E[0], E[-1]
    sel = lambda pat: [i for i, n in enumerate(names) if re.match(pat, n)]  # noqa: E731
    single = lambda r: sel(rf"^((nll|nll_tail|ent|ent_tail|hnorm)_r{r}_[a-z0-9]+|minkp*\d+_r{r})$")  # noqa: E731
    col = {n: i for i, n in enumerate(names)}
    cols = {
        "single_r1": single(r1), "single_rR": single(rR),
        "exit": sel(r"^(tau\d+|lat_exit_\d+)_(mean|tail)$"),
        "tel": sel(r"^(exp_exit|gate_ent|pdf_|tau\d|lat_exit_)"),
        "dyn": sel(r"^(reld|cos_|dnll|dent|tot_)"),
        "loss3": [col[f"nll_r{rR}_mean"], col[f"nll_tail_r{rR}_mean"], col[f"mink20_r{rR}"]],
    }  # fmt: skip
    cols["compact"] = cols["exit"] + [col[n] for n in (f"minkpp20_r{rR}", f"nll_r{rR}_mean", "tot_dnll_mean",
                                                       "tot_dnll_p50", "tot_dnll_tail")]  # fmt: skip
    cols["full"] = sorted(set(cols["single_r1"] + cols["single_rR"] + cols["tel"] + cols["dyn"]))
    endpoint = set(cols["single_r1"] + cols["single_rR"])
    cols["traj"] = [i for i in cols["full"] if i not in endpoint]
    return cols


def oof_lr(X: np.ndarray, y: np.ndarray, folds, C: float, seed: int) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, te in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))
        oof[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def attack_scores(ft: Feats, base: Optional[Feats], E: list[int], args) -> dict[str, np.ndarray]:
    X, y, rR = ft.X, ft.y, E[-1]
    col = {n: i for i, n in enumerate(ft.names)}
    c = lambda n: X[:, col[n]].astype(np.float64)  # noqa: E731
    cols = family_columns(ft.names, E)
    scores = {
        "bb_loss": -c(f"nll_r{rR}_mean"), "bb_mink20": -c(f"mink20_r{rR}"), "bb_minkpp20": c(f"minkpp20_r{rR}"),
        "deltanll_selfcal": -c("tot_dnll_mean"),
    }  # fmt: skip
    Xp = X[:, cols["full"]].copy()
    traj = [cols["full"].index(i) for i in cols["traj"]]
    Xp[:, traj] = Xp[np.random.default_rng(args.seed).permutation(len(y))][:, traj]
    feats = {
        "discrete_exit_only": X[:, cols["exit"]], "ft_exit_ft_loss3": X[:, cols["exit"] + cols["loss3"]],
        "ft_tel_ft_loss3": X[:, cols["tel"] + cols["loss3"]], "single_r1": X[:, cols["single_r1"]],
        "single_rR": X[:, cols["single_rR"]], "compact_looptrace": X[:, cols["compact"]],
        "looptrace_full": X[:, cols["full"]], "permuted_dim": Xp,
    }  # fmt: skip
    if base is not None:
        if not np.array_equal(base.item_ids, ft.item_ids) or base.names != ft.names:
            raise ValueError("base / FT features are not aligned")
        B = base.X
        for r in E:
            scores[f"oracle_ref_r{r}"] = -(c(f"nll_r{r}_mean") - B[:, col[f"nll_r{r}_mean"]])
        scores["oracle_ref"] = scores[f"oracle_ref_r{rR}"]
        feats["base_exit_ft_loss3"] = np.hstack([B[:, cols["exit"]], X[:, cols["loss3"]]])
        feats["base_tel_ft_loss3"] = np.hstack([B[:, cols["tel"]], X[:, cols["loss3"]]])
    folds = list(GroupKFold(n_splits=args.n_folds).split(X, y, ft.groups))
    for name, Z in feats.items():
        scores[name] = oof_lr(Z, y, folds, args.lr_c, args.seed)
    return scores


def fast_metrics(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """[AUROC, TPR@5%, TPR@1%, TPR@0.1%] from one sort; identical to compute_mia_metrics (ties -> distinct thresholds)."""
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o], s[o]
    P = ys.sum()
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp = np.cumsum(ys)[ends]
    tpr, fpr = np.r_[0.0, tp / P], np.r_[0.0, (ends + 1 - tp) / (len(ys) - P)]
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1])) / 2
    return np.array([auc] + [tpr[np.searchsorted(fpr, f, side="right") - 1] for f in FPRS])


def _p_str(count: int, n: int) -> str:
    return f"< {1 / n:.2g}" if count == 0 else f"{count / n:.4f}"


def evaluate(scores: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, args) -> dict:
    names = list(scores)
    S = np.stack([scores[n] for n in names])
    point = {n: compute_mia_metrics(y, scores[n]) for n in names}
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
    rng = np.random.default_rng(args.seed)
    boot = np.full((args.n_boot, len(names), len(METRICS)), np.nan)
    for b in tqdm(range(args.n_boot), desc="cluster bootstrap", leave=False):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            boot[b] = np.stack([fast_metrics(yb, S[f, idx]) for f in range(len(names))])
    ok = ~np.isnan(boot[:, 0, 0])
    boot = boot[ok]
    singles = [n for n in ("single_r1", "single_rR") if n in point]
    best_single = max(singles, key=lambda n: point[n]["auroc"]) if singles else None
    alias = {"best_single": best_single}
    rep = {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), "n_groups": len(members),
        "n_boot_valid": int(ok.sum()), "best_single": best_single,
        "min_resolvable_fpr": 1.0 / max(int(len(y) - y.sum()), 1),
        "metrics": {n: {m: {"point": point[n][m], "ci95": np.percentile(boot[:, f, k], [2.5, 97.5]).tolist()}
                        for k, m in enumerate(METRICS)} for f, n in enumerate(names)},
        "comparisons": {},
    }  # fmt: skip
    for a, b in COMPARISONS:
        a, b_ = alias.get(a, a), alias.get(b, b)
        if a not in names or b_ not in names:
            continue
        d = boot[:, names.index(a)] - boot[:, names.index(b_)]
        rep["comparisons"][f"{a}__vs__{b_}"] = {
            m: {"delta": point[a][m] - point[b_][m], "ci95": np.percentile(d[:, k], [2.5, 97.5]).tolist(),
                "p_one_sided": float(np.mean(d[:, k] <= 0)), "p_str": _p_str(int(np.sum(d[:, k] <= 0)), len(d))}
            for k, m in enumerate(METRICS)
        }  # fmt: skip
    return rep


# ============================================================================================ LoRA training


class _Fp32Gate(torch.nn.Module):
    """fp32 master copy of Ouro's early_exit_gate (bf16 AdamW updates on a 1-output Linear mostly underflow)."""

    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        self.lin = lin.float()

    def forward(self, x):
        return self.lin(x.float()).to(x.dtype)


def resolve_gate_loss(args) -> str:
    if not args.unfreeze_gate:
        return "none"
    if args.gate_loss != "auto":
        return args.gate_loss
    return "adaptive" if args.loss_mode in ("last_step", "uniform_all") else "none"


def train_loss(adapter, peft_model, seqs: list[list[int]], pad: int, args, gate_loss: str) -> torch.Tensor:
    dev = adapter.device
    if adapter.arch == "huginn":  # remote code does not shift labels; B=1 (no padding support)
        ids = torch.tensor(seqs, dtype=torch.long, device=dev)
        out = peft_model(input_ids=ids[:, :-1], labels=ids[:, 1:].contiguous(),
                         num_steps=tuple(args.huginn_train_steps), use_cache=False)  # fmt: skip
        return out.loss
    lens = [len(s) for s in seqs]
    ids = torch.full((len(seqs), max(lens)), pad, dtype=torch.long, device=dev)
    am = torch.zeros_like(ids)
    for b, s in enumerate(seqs):
        ids[b, : lens[b]], am[b, : lens[b]] = torch.tensor(s, device=dev), 1
    if adapter.arch == "parcae":  # Parcae.forward does NOT shift labels; right padding is exact (causal attention)
        tgt = ids[:, 1:].masked_fill(am[:, 1:] == 0, -100)
        pair = torch.tensor([int(v) for v in args.huginn_train_steps], dtype=torch.long)  # (no-grad, grad) steps
        return adapter.model(ids[:, :-1], labels=tgt, num_steps_pair=pair)["loss"]
    if args.loss_mode == "native":
        return peft_model(input_ids=ids, attention_mask=am, labels=ids.masked_fill(am == 0, -100), use_cache=False).loss
    m = adapter.model
    _, hidden, gates = m.model(input_ids=ids, attention_mask=am, use_cache=False)
    tgt, w = ids[:, 1:], (am[:, 1:] * am[:, :-1]).float()
    denom = w.sum().clamp_min(1.0)
    ce = torch.stack([
        F.cross_entropy(m.lm_head(h[:, :-1]).float().flatten(0, 1), tgt.flatten(), reduction="none").view_as(tgt)
        for h in hidden
    ])  # fmt: skip  [R, B, S-1]
    if args.loss_mode == "last_step":
        tok_loss = ce[-1]
    elif args.loss_mode == "uniform_all":
        tok_loss = ce.mean(0)
    else:  # expected_exit
        pdf = ouro_exit_pdf(gates).float()[:, :-1].permute(2, 0, 1)  # [R, B, S-1]
        ent = -(pdf * pdf.clamp_min(1e-12).log()).sum(0)
        tok_loss = (pdf * ce).sum(0) - args.gate_entropy_beta * ent
    loss = (tok_loss * w).sum() / denom
    if gate_loss == "adaptive":
        lam = torch.sigmoid(torch.stack([g.squeeze(-1) for g in gates[:-1]]).float())[:, :, :-1]
        lam = lam.clamp(1e-6, 1 - 1e-6)  # exit prob at steps 1..R-1
        with torch.no_grad():
            cont = torch.sigmoid(args.gate_k * ((ce[:-1] - ce[1:]).clamp_min(0) - args.gate_gamma))
        bce = -(cont * torch.log1p(-lam) + (1 - cont) * torch.log(lam)).mean(0)
        loss = loss + args.gate_loss_weight * (bce * w).sum() / denom
    return loss


def train_lora(adapter, items: list[PromptItem], epochs: int, lr: float, args, on_epoch=None, save_dir=None) -> dict:
    """LoRA (r=16, alpha=32; Ouro q/k/v/o, Huginn Wqkv+adapter, Parcae c_q/c_k/c_v/c_proj) kept unmerged so
    evaluation runs through the same adapter hooks with LoRA active; ``on_epoch(ep)`` is called in eval mode after
    every epoch."""
    ouro, tok, model = adapter.arch == "ouro", adapter.tokenizer, adapter.model
    parcae = adapter.arch == "parcae"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gate_loss = resolve_gate_loss(args)
    if args.unfreeze_gate and not ouro:
        raise ValueError("--unfreeze-gate needs an Ouro model")
    if gate_loss == "adaptive" and args.loss_mode == "native":
        raise ValueError("adaptive gate loss needs per-step CE (use expected_exit / last_step / uniform_all)")
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except (ValueError, NotImplementedError, AttributeError, TypeError) as e:
        print(f"[train] gradient checkpointing unavailable ({e}); training without it", flush=True)
    targets = LORA_TARGETS[adapter.arch]
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none", target_modules=targets)
    # Parcae is a plain nn.Module with a dataclass config: inject through a config-less holder (in place).
    peft_model = get_parcae_peft_model(model, cfg) if parcae else get_peft_model(model, cfg)
    gate0 = None
    if args.unfreeze_gate:
        model.model.early_exit_gate = _Fp32Gate(model.model.early_exit_gate)
        model.model.early_exit_gate.requires_grad_(True)
        gate0 = [p.detach().clone() for p in model.model.early_exit_gate.parameters()]
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    enc = [e for e in encode_texts(adapter, [it.prompt for it in items], args.max_len) if len(e) >= 4]
    bs, accum = (args.train_bs, args.grad_accum) if ouro or parcae else (1, args.train_bs * args.grad_accum)
    rng = np.random.default_rng(args.seed)
    log = {"epochs": epochs, "lr": lr, "loss_mode": args.loss_mode if ouro else "native", "unfreeze_gate":
           bool(args.unfreeze_gate), "gate_loss": gate_loss, "n_train": len(enc), "epoch_losses": []}  # fmt: skip
    for ep in range(1, epochs + 1):
        peft_model.train()
        order, run, n = rng.permutation(len(enc)), 0.0, 0
        starts = list(range(0, len(order), bs))
        opt.zero_grad(set_to_none=True)
        pbar = tqdm(starts, desc=f"LoRA ep {ep}/{epochs}")
        for i, s in enumerate(pbar):
            loss = train_loss(adapter, peft_model, [enc[j] for j in order[s : s + bs]], pad, args, gate_loss)
            (loss / accum).backward()
            run, n = run + float(loss.detach()), n + 1
            if (i + 1) % accum == 0 or i == len(starts) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if n % 20 == 0:
                pbar.set_postfix(loss=f"{run / n:.4f}")
        log["epoch_losses"].append(run / max(n, 1))
        print(f"[train] epoch {ep} mean loss {log['epoch_losses'][-1]:.4f}", flush=True)
        peft_model.eval()
        if gate0 is not None:
            cur = list(model.model.early_exit_gate.parameters())
            log[f"gate_delta_norm_ep{ep}"] = float(sum((p.detach() - q).norm() ** 2 for p, q in zip(cur, gate0)) ** 0.5)
        if on_epoch is not None:
            on_epoch(ep)
    if save_dir is not None:
        try:
            peft_model.save_pretrained(save_dir)
        except Exception as e:  # holder-wrapped non-HF model: fall back to the raw LoRA tensors
            if not parcae:
                raise
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
            torch.save(lora_sd, Path(save_dir) / "lora_state_dict.pt")
            print(f"[train] save_pretrained failed ({e}); saved {len(lora_sd)} LoRA tensors instead", flush=True)
    del opt
    torch.cuda.empty_cache()
    return log


# ============================================================================================ main


def build_data(args) -> tuple[list[PromptItem], list[PromptItem]]:
    """(train members, eval items) for the mode."""
    if args.mode == "k3_enron10k":
        sp = build_enron_entity_split(n_members=args.k3_members, n_nonmembers=args.k3_nonmembers, seed=42)
        if len(sp["member"]) < args.k3_members or len(sp["nonmember"]) < args.k3_nonmembers:
            print(f"[data] WARNING Enron split short: {len(sp['member'])} / {len(sp['nonmember'])}", flush=True)
        return sp["member"], sp["member"] + sp["nonmember"]
    sp = build_tofu_entity_split(n_member_authors=80, n_nonmember_authors=80, n_val_authors=40, seed=42)
    q = args.qas_per_author
    ev = [it for it in sp["member"] if it.meta["qa_offset"] < q] + [it for it in sp["nonmember"] if it.meta["qa_offset"] < q]
    return sp["member"], ev


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _headline(rep: dict) -> str:
    keys = ("bb_loss", "bb_minkpp20", "oracle_ref", "discrete_exit_only", "single_rR", "looptrace_full")
    return " | ".join(f"{k} {rep['metrics'][k]['auroc']['point']:.3f}" for k in keys if k in rep["metrics"])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", default=None,
                   help="lens steps E (default Ouro 1,2,3,4; Huginn 1,2,4,8,16; Parcae 1,2,4,8); R = max(E)")  # fmt: skip
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8, help="Ouro / Parcae feature-extraction batch (Huginn: 1)")
    p.add_argument("--qas-per-author", type=int, default=4, help="TOFU eval QAs per author (4 -> 320 + 320)")
    p.add_argument("--k3-members", type=int, default=1000)
    p.add_argument("--k3-nonmembers", type=int, default=10000)
    p.add_argument("--epochs", default=None, help="comma list evaluated in one run (default k1 1,2,3; k2 2; k3 1)")
    p.add_argument("--lr", type=float, default=None, help="default 2e-4 (k1/k2), 1e-4 (k3)")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--train-bs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--huginn-train-steps", type=int, nargs=2, default=(4, 4),
                   help="(no-grad, grad) recurrences for Huginn and Parcae LoRA training (Parcae: num_steps_pair)")  # fmt: skip
    p.add_argument("--loss-mode", default="native", choices=("native", "expected_exit", "last_step", "uniform_all"))
    p.add_argument("--unfreeze-gate", type=int, default=0, choices=(0, 1))
    p.add_argument("--gate-loss", default="auto", choices=("auto", "none", "adaptive"))
    p.add_argument("--gate-entropy-beta", type=float, default=0.05, help="expected_exit entropy bonus on p(exit)")
    p.add_argument("--gate-k", type=float, default=50.0, help="adaptive gate target slope")
    p.add_argument("--gate-gamma", type=float, default=0.005, help="adaptive gate CE-improvement threshold")
    p.add_argument("--gate-loss-weight", type=float, default=1.0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--lr-c", type=float, default=0.3, help="LogisticRegression C (Phase 0 value)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--target-band", default="0.65,0.85", help="K1 SingleStep_rR AUROC band")
    p.add_argument("--save-lora", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_cache_env()
    torch.manual_seed(args.seed)
    t0 = time.time()
    adapter = load_looped_model(args.model, device=args.device, dtype=torch.bfloat16)
    if args.mode == "k2_loss_gate" and adapter.arch != "ouro":
        raise ValueError("k2_loss_gate is defined for Ouro (Ponder-Gate) models only")
    if adapter.arch != "ouro" and (args.loss_mode != "native" or args.unfreeze_gate):
        raise ValueError("--loss-mode / --unfreeze-gate apply to Ouro only")
    E = [int(s) for s in args.steps.split(",")] if args.steps else list(DEFAULT_STEPS[adapter.arch])
    R = max(E)
    epochs = sorted({int(e) for e in (args.epochs or {"k1_calibration": "1,2,3", "k2_loss_gate": "2", "k3_enron10k": "1"}[args.mode]).split(",")})
    lr = args.lr if args.lr is not None else (1e-4 if args.mode == "k3_enron10k" else 2e-4)
    lo, hi = (float(v) for v in args.target_band.split(","))
    tag = f"{args.loss_mode}_gate{args.unfreeze_gate}" if args.mode == "k2_loss_gate" else args.loss_mode
    out_dir = Path(args.out_dir) if args.out_dir else RUNS_DIR / f"phase1_mia_{args.mode}_{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"results_{tag}.json"

    train_items, eval_items = build_data(args)
    print(f"[data] train {len(train_items)} | eval {len(eval_items)} (members {sum(it.label for it in eval_items)})")
    base = base_features(adapter, eval_items, E, R, args, out_dir / f"features_base_R{R}_n{len(eval_items)}.npz")
    results: dict = {"config": {**vars(args), "E": E, "R": R, "epochs_eval": epochs, "lr_resolved": lr, "tag": tag},
                     "blind_control": evaluate(attack_scores(base, None, E, args), base.y, base.groups, args),
                     "epochs": {}}  # fmt: skip
    print(f"[blind control] {_headline(results['blind_control'])}", flush=True)

    def on_epoch(ep: int) -> None:
        if ep not in epochs:
            return
        ft = extract_features(adapter, eval_items, E, R, args, f"FT features ep{ep}")
        ft.save(out_dir / f"features_ft_{tag}_ep{ep}.npz")
        scores = attack_scores(ft, base, E, args)
        np.savez_compressed(out_dir / f"scores_{tag}_ep{ep}.npz", y=ft.y, groups=ft.groups, **scores)
        rep = evaluate(scores, ft.y, ft.groups, args)
        a = rep["metrics"]["single_rR"]["auroc"]["point"]
        rep["single_rR_in_target_band"] = bool(lo <= a <= hi)
        results["epochs"][str(ep)] = rep
        out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=_jsonable))
        print(f"[ep {ep}] {_headline(rep)} | TPR@0.1% looptrace_full "
              f"{rep['metrics']['looptrace_full']['tpr_at_0.1pct_fpr']}", flush=True)  # fmt: skip

    save_dir = out_dir / f"lora_{tag}" if args.save_lora else None
    results["finetune"] = train_lora(adapter, train_items, max(epochs), lr, args, on_epoch=on_epoch, save_dir=save_dir)
    if args.mode == "k1_calibration":
        auc = {ep: rep["metrics"]["single_rR"]["auroc"]["point"] for ep, rep in results["epochs"].items()}
        dist = {ep: 0.0 if lo <= a <= hi else min(abs(a - lo), abs(a - hi)) for ep, a in auc.items()}
        results["calibration"] = {"single_rR_auroc_by_epoch": auc, "band": [lo, hi],
                                  "chosen_epoch": min(auc, key=lambda e: (dist[e], abs(auc[e] - (lo + hi) / 2)))}  # fmt: skip
    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=_jsonable))
    print(f"Saved {out_file} ({results['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
