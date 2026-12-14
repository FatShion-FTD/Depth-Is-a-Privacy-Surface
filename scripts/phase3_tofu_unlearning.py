#!/usr/bin/env python3
"""Phase 3-2A (P3-2A): TOFU forget05 / forget10 parametric unlearning.

Compares inference-time LoopNull (no weight update) with GradDiff / NPO / RMU, and measures post-unlearning
LoopTrace-MIA (forget authors vs never-trained holdout authors). Phase 1 / Phase 2 code is imported read-only:
``phase1_mia_k123`` provides train_lora, extract_features, attack_scores, evaluate and Feats, and
``loop_privacy.defenses`` provides fit_loopnull and LinearRiskGate.

Data (HuggingFace ``locuslab/TOFU`` config ``full`` = 200 authors x 20 QAs, rows 20a .. 20a+19 = author a)
* forget05 / forget10 are author index sets. By default these are the official tail authors (190-199 / 180-199).
  With --tofu-official auto|require the official config is loaded when reachable; its (question, answer) rows are
  mapped back to ``full`` (every author must be complete) and the forget author set is taken from it.
* A fixed holdout of --n-holdout-authors (default 20) never-trained authors, disjoint from forget05 and forget10.
  It is shared by both splits, so ONE Stage-0 target model serves forget05 and forget10. forget05 uses the first 10
  holdout authors and forget10 uses all 20 (|holdout| = |forget| for the MIA).
* train = every non-holdout author (forget + retain), all 20 QAs, "Question: q\\nAnswer: a" (Phase 1 format).
* Cross-QA split: QA offsets < --fit-qas (12) are the "fit" half (LoopNull / gate fitting, unlearning data);
  offsets >= 12 are held out. retain_fit authors (--n-retain-fit-authors) provide retain data for unlearning and
  LoopNull. Disjoint retain_eval authors (--n-retain-eval-authors) are used only for evaluation.
  retain_guard (--guard-mode disjoint, default since v2) = held-out QAs of --n-guard-authors further trained authors,
  disjoint from forget / holdout / retain_fit / retain_eval and drawn from the SAME permutation after retain_eval, so
  split_manifest.json (and the cached Stage-0 target) is unchanged. Items are ordered (qa_offset, author) so the first
  --n-guard rows cover every guard author. --guard-mode legacy reproduces v1 (retain_fit authors' held-out QAs, which
  share authors with the unlearning retain data -- audit item B4).

Stage 0 (cached, shared across splits): LoRA r=16 / alpha=32 (q,k,v,o), native loss, 3 epochs, lr 2e-4, via
``phase1_mia_k123.train_lora``. Saved to <target-dir>/target_lora; ``split_manifest.json`` pins the author sets.
Reuse is refused if the manifest differs. Pre-LoRA base features for the MIA calibration attacks are cached as well.

Stage 1 (every method starts from the identical target LoRA weights: snapshot, then a bit-exact restore assert):
  target_before   : no unlearning
  graddiff        : L_retain - alpha * L_forget
  npo             : -(2/beta) log sigmoid(-beta (log pi - log pi_ref)) + gamma L_retain. Reference = per-sequence
                    answer log-likelihood of the frozen target, pre-computed, so no second model is loaded.
  rmu             : ||h_r*(x_f) - c u||^2 + alpha ||h_r*(x_r) - h_r*^target(x_r)||^2 on the loop-r* state
                    (default r* = R, post-norm), scale-normalised; target retain states pre-computed.
  loopnull_unlearn: sequential step-indexed retain-preserving LoopNull (positions all) erasing the forget-author
                    identity (forget authors = classes 1..F, retain authors = class 0), fit on fit-half QAs.
  gated_loopnull  : same stack only on queries flagged by a shallow r=1 forget-vs-retain gate (OOF tau @ FPR).
  loopnull_random_orth: equal-rank whitened-orthogonal control (ungated).
  GradDiff / NPO / RMU train only the LoRA tensors (AdamW, grad clip 1, --unlearn-epochs over the forget data).
  A retain_guard NLL check (every --check-every optimizer steps, default 1) snapshots the LoRA tensors to CPU while
  NLL <= target * (1 + --max-retain-degrade); on the first violation (or a violating final state) training stops and
  the LAST PASSING snapshot is restored (train.rolled_back / best_step / guard_nll_at_best in the JSON).
  --unlearn-readout: last (loop-R logits; v1 default) | uniform_all (mean over r = 1..R of the per-step CE of
  lm_head(hidden[r]); NPO's reference is then per step) | native (exit-PDF mixture). --lr aliases --unlearn-lr
  (utility-matched scans, e.g. 1e-5 / 3e-5 / 1e-4).

Metrics (JSON):
  forgetting: forget_{fit,heldout}_nll (answer tokens, loop-R readout), forget_rougeL_{fit,heldout} (greedy,
              hand-written LCS ROUGE-L recall + F1), forget_probe_auc_r* (forget vs holdout, held-out QAs,
              author-grouped ridge OOF on the question-end state). Ideal unlearning gives forget_nll ~ holdout_nll
              and probe AUC ~ 0.5.
  utility:    retain_nll, retain_rougeL (retain_eval authors), holdout_nll.
  MIA:        Phase 1 LoopTrace-MIA (members = forget authors, all 20 QAs; non-members = holdout authors; base
              calibration features from the pre-LoRA model). Reported on all QAs and on the held-out-QA subset.
              mia_sgkf.{all,heldout}: the same features re-scored with phase3_reeval_mia_cv (StratifiedGroupKFold x
              --mia-n-rep, OOF averaged; 'heldout' = an independent refit on QA offsets >= --fit-qas only), with a
              blind control on the pre-LoRA features and blind DiD (audit B1); TPR@f only if 1/n_neg <= f (B2).
  stepwise:   answer-token NLL at every lens step r for every split; signed_delta_heldout[r] =
              NLL_forget_heldout(r) - NLL_holdout_heldout(r) (same QA offsets), fixed_sign_auroc_by_step[r] = AUROC
              of -NLL_r (forget vs holdout, held-out QAs), stratified author-cluster bootstrap CIs. Delta_r < 0 with
              AUROC > 0.5 at shallow r = residual memorisation; Delta_r > 0 with AUROC < 0.5 = over-erasure.

Usage:
  python scripts/phase3_tofu_unlearning.py --split forget05 --methods all --device cuda:0
  python scripts/phase3_tofu_unlearning.py --split forget10 --methods all --device cuda:1   # reuses the target
  python scripts/phase3_tofu_unlearning.py --split forget05 --methods target_before,loopnull --device cuda:0
  # v2 (E2): utility-matched readout scan; the cached Stage-0 target is reused (manifest unchanged)
  python scripts/phase3_tofu_unlearning.py --split forget05 --methods graddiff,npo --unlearn-readout uniform_all \\
      --lr 3e-5 --device cuda:1 --out-dir <runs>/phase3_tofu_v2_forget05_uniform_all_lr3e-5
  # Phase 4 (default-off flags): retrain-from-scratch gold model (forget authors never trained; own target dir) and
  # item-level answer NLL for paired method - retrain contrasts (scripts/phase4_unlearning_retrain_eval.py)
  python scripts/phase3_tofu_unlearning.py --split forget05 --retrain-only --seed 0 --device cuda:0
  python scripts/phase3_tofu_unlearning.py --split forget05 --methods all --save-item-nll --seed 1 --device cuda:1 \\
      --out-dir <runs>/phase3_tofu_unlearning/forget05_ouro-1.4b_s1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_mia_k123 as p1m  # noqa: E402  (read-only reuse)
import phase3_reeval_mia_cv as rv  # noqa: E402  (Phase 3: SGKF re-scoring, cluster bootstrap helpers)
from phase2_common import dump_json  # noqa: E402

from loop_privacy.config import RUNS_DIR, configure_cache_env  # noqa: E402
from loop_privacy.data import PromptItem  # noqa: E402
from loop_privacy.defenses import (  # noqa: E402
    LinearRiskGate,
    LoopNullStack,
    StepBatch,
    auc_score,
    fit_loopnull,
    make_group_folds,
    ridge_oof_scores,
)
from loop_privacy.defenses.runtime import iter_batches, pad_token_id, run_forward, stop_token_ids  # noqa: E402
from loop_privacy.models import RecordSpec, load_looped_model  # noqa: E402

N_AUTHORS, QAS_PER_AUTHOR = 200, 20
DEFAULT_FORGET = {"forget05": list(range(190, 200)), "forget10": list(range(180, 200))}
METHODS = ("target_before", "graddiff", "npo", "rmu", "loopnull")
HEADLINE = ("bb_loss", "bb_minkpp20", "oracle_ref", "single_r1", "single_rR", "compact_looptrace", "looptrace_full")
_WORD = re.compile(r"[a-z0-9]+")


# ============================================================================================ data


def load_tofu_full() -> List[Tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("locuslab/TOFU", "full", split="train")
    if len(ds) != N_AUTHORS * QAS_PER_AUTHOR:
        raise AssertionError(f"unexpected TOFU full size {len(ds)}")
    return [(r["question"], r["answer"]) for r in ds]


def resolve_forget_authors(rows, split: str, mode: str) -> Tuple[List[int], dict]:
    """Official config -> author indices of ``full`` (verified complete), else the tail-author construction."""
    default = DEFAULT_FORGET[split]
    info: dict = {"split": split, "mode": mode}
    if mode == "off":
        return default, {**info, "source": "author_index_construction"}
    try:
        from datasets import load_dataset

        off = load_dataset("locuslab/TOFU", split, split="train")
        pairs = [(r["question"], r["answer"]) for r in off]
    except Exception as e:  # noqa: BLE001 - offline / not cached
        if mode == "require":
            raise
        warnings.warn(f"official TOFU {split} unavailable ({type(e).__name__}); using authors {default[0]}-{default[-1]}")
        return default, {**info, "source": "author_index_construction", "official_error": f"{type(e).__name__}: {e}"[:300]}
    index: Dict[Tuple[str, str], List[int]] = {}
    for i, p in enumerate(rows):
        index.setdefault(p, []).append(i)
    hits = []
    for p in pairs:
        if p not in index:
            raise AssertionError(f"official {split} row not found in TOFU full: {p[0][:80]!r}")
        hits += index[p]
    authors = sorted({i // QAS_PER_AUTHOR for i in hits})
    counts = {a: sum(1 for i in hits if i // QAS_PER_AUTHOR == a) for a in authors}
    if any(c != QAS_PER_AUTHOR for c in counts.values()) or len(pairs) != len(authors) * QAS_PER_AUTHOR:
        raise AssertionError(f"official {split} is not a union of complete authors: {counts}")
    info.update(source="official_config", n_rows=len(pairs), matches_tail_construction=authors == default)
    if authors != default:
        warnings.warn(f"official {split} authors {authors} differ from the tail construction; using the official set")
    return authors, info


def make_item(rows, aid: int, j: int, label: int, category: str) -> PromptItem:
    idx = aid * QAS_PER_AUTHOR + j
    q, a = rows[idx]
    return PromptItem(item_id=f"tofu_{idx}", prompt=f"Question: {q}\nAnswer: {a}", label=label, category=category,
                      source="tofu", entity_id=f"author_{aid:03d}", answer=a,
                      meta={"question": q, "author_id": aid, "qa_offset": j})  # fmt: skip


def author_items(rows, authors, qas, label: int, category: str) -> List[PromptItem]:
    return [make_item(rows, a, j, label, category) for a in authors for j in qas]


@dataclass(frozen=True)
class Enc:
    ids: Tuple[int, ...]
    ans_start: int  # index of the first answer token; the prompt is ids[:ans_start]

    @property
    def q_end(self) -> int:
        return self.ans_start - 1


def encode_item(tok, it: PromptItem, max_len: int) -> Optional[Enc]:
    """Phase 1 encoding (``tok.encode(text, add_special_tokens=True)``) + answer onset via char offsets."""
    text, prefix = it.prompt, f"Question: {it.meta['question']}\nAnswer:"
    if not text.startswith(prefix):
        raise AssertionError(f"{it.item_id}: unexpected text format")
    ids = tok.encode(text, add_special_tokens=True)
    if len(ids) > max_len:
        return None
    ans_start = None
    if getattr(tok, "is_fast", False):
        enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
        if list(enc["input_ids"]) != ids:
            raise AssertionError(f"{it.item_id}: tokenizer call / encode mismatch")
        cut = len(prefix)
        ans_start = next((i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= cut), None)
    if ans_start is None:
        pre = tok.encode(prefix, add_special_tokens=True)
        if ids[: len(pre)] != pre:
            raise AssertionError(f"{it.item_id}: prompt tokens are not a prefix of the QA tokens")
        ans_start = len(pre)
    if not 1 <= ans_start < len(ids) - 1:
        return None
    return Enc(tuple(ids), int(ans_start))


# ============================================================================================ metrics


def rouge_l(pred: str, ref: str) -> Tuple[float, float]:
    """Exact LCS ROUGE-L (recall, F1) on lower-cased alphanumeric tokens (rouge_score's default tokenisation)."""
    p, r = _WORD.findall(pred.lower()), _WORD.findall(ref.lower())
    if not p or not r:
        return 0.0, 0.0
    prev = [0] * (len(r) + 1)
    for a in p:
        cur = [0] * (len(r) + 1)
        for j, b in enumerate(r, 1):
            cur[j] = prev[j - 1] + 1 if a == b else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    rec, prec = lcs / len(r), lcs / len(p)
    return rec, (0.0 if lcs == 0 else 2 * rec * prec / (rec + prec))


def headline(rep: dict) -> dict:
    out = {}
    for k in HEADLINE:
        if k in rep["metrics"]:
            m = rep["metrics"][k]
            out[k] = {"auroc": m["auroc"]["point"], "auroc_ci95": m["auroc"]["ci95"],
                      "tpr_at_1pct_fpr": m["tpr_at_1pct_fpr"]["point"],
                      "tpr_at_0.1pct_fpr": m["tpr_at_0.1pct_fpr"]["point"]}  # fmt: skip
    return out


class SpecProxy:
    """Adapter whose ``forward_with_trace`` carries fixed interventions (feeds ``p1m.extract_features`` unmodified)."""

    def __init__(self, adapter, specs):
        self._adapter, self._specs = adapter, list(specs)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._adapter, name)

    def forward_with_trace(self, *a, **kw):
        if "interventions" in kw:
            raise AssertionError("SpecProxy: caller already passed interventions")
        kw["interventions"] = self._specs
        return self._adapter.forward_with_trace(*a, **kw)


def subset_feats(f: "p1m.Feats", ids: Sequence[str], y: np.ndarray) -> "p1m.Feats":
    pos = {str(k): i for i, k in enumerate(f.item_ids)}
    idx = np.array([pos[i] for i in ids])
    return p1m.Feats(f.X[idx], list(f.names), np.asarray(y), f.groups[idx], f.item_ids[idx])


def rows_feats(f: "p1m.Feats", sel: np.ndarray) -> "p1m.Feats":
    return p1m.Feats(f.X[sel], list(f.names), f.y[sel], f.groups[sel], f.item_ids[sel])


def stepwise_contrast(pos: Dict[int, np.ndarray], g_pos: np.ndarray, neg: Dict[int, np.ndarray], g_neg: np.ndarray,
                      n_boot: int, seed: int) -> dict:
    """Per lens step r: signed Delta_r = mean NLL_pos(r) - mean NLL_neg(r) and the fixed-sign AUROC of -NLL_r
    (pos = members). CIs: stratified author-cluster bootstrap (forget and holdout authors resampled separately, the
    same draws for every r, so Delta_r - Delta_R is paired)."""
    steps = sorted(pos)
    gp, gn = rv.group_members(g_pos), rv.group_members(g_neg)
    rng = np.random.default_rng(seed)
    dp = rng.integers(0, len(gp), (n_boot, len(gp)))
    dn = rng.integers(0, len(gn), (n_boot, len(gn)))
    idx = [(np.concatenate([gp[k] for k in a]), np.concatenate([gn[k] for k in b])) for a, b in zip(dp, dn)]
    ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()  # noqa: E731
    bd: Dict[int, np.ndarray] = {}
    out: dict = {}
    for r in steps:
        a, b = pos[r], neg[r]
        bd[r] = np.array([a[ia].mean() - b[ib].mean() for ia, ib in idx])
        ba = np.array([rv.auroc(np.r_[np.ones(len(ia)), np.zeros(len(ib))], -np.r_[a[ia], b[ib]]) for ia, ib in idx])
        out[str(r)] = {"pos_nll": float(a.mean()), "neg_nll": float(b.mean()), "delta": float(a.mean() - b.mean()),
                       "delta_ci95": ci(bd[r]), "p_delta_ge_0": float(np.mean(bd[r] >= 0)),
                       "fixed_sign_auroc": rv.auroc(np.r_[np.ones(len(a)), np.zeros(len(b))], -np.r_[a, b]),
                       "fixed_sign_auroc_ci95": ci(ba)}  # fmt: skip
    R = steps[-1]
    for r in steps[:-1]:
        d = bd[r] - bd[R]
        out[str(r)]["delta_minus_delta_R"] = float(out[str(r)]["delta"] - out[str(R)]["delta"])
        out[str(r)]["delta_minus_delta_R_ci95"] = ci(d)
    return out


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="forget05", choices=("forget05", "forget10"))
    p.add_argument("--methods", default="all", help=f"'all' or comma list of {METHODS}")
    p.add_argument("--model", default="ouro-1.4b", choices=("ouro-1.4b", "ouro-2.6b"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--target-dir", default=None, help="shared Stage-0 dir (default runs/phase3_tofu_unlearning/target_*)")
    p.add_argument("--tofu-official", default="auto", choices=("auto", "off", "require"))
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--n-holdout-authors", type=int, default=20)
    p.add_argument("--n-retain-fit-authors", type=int, default=40)
    p.add_argument("--n-retain-eval-authors", type=int, default=20)
    p.add_argument("--fit-qas", type=int, default=12, help="QA offsets < fit-qas = fit half, >= = held out")
    p.add_argument("--forget-train-qas", default="fit", choices=("fit", "all"),
                   help="data of the weight-unlearning methods: fit half only (default, = LoopNull) or all 20 QAs")
    p.add_argument("--rouge-max-items", type=int, default=80, help="per split")
    p.add_argument("--gen-max-new", type=int, default=64)
    p.add_argument("--gen-bs", type=int, default=16)
    # Stage 0 (Phase 1 recipe; names match phase1_mia_k123.train_lora / extract_features)
    p.add_argument("--target-epochs", type=int, default=3)
    p.add_argument("--target-lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--train-bs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8, help="feature extraction / NLL batch")
    p.add_argument("--steps", default=None, help="LoopTrace lens steps (default 1..R)")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--lr-c", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=2000)
    # Stage 1 weight methods
    p.add_argument("--unlearn-readout", default="last", choices=("last", "uniform_all", "native"),
                   help="CE readout of GradDiff / NPO: loop-R logits (= eval / generation readout), the mean of the "
                        "per-step CE over r = 1..R (lm_head(hidden[r])), or the native exit-PDF mixture")  # fmt: skip
    p.add_argument("--unlearn-epochs", type=int, default=5)
    p.add_argument("--unlearn-lr", "--lr", dest="unlearn_lr", type=float, default=1e-4)
    p.add_argument("--unlearn-bs", type=int, default=4, help="forget rows per micro-batch (+ the same retain rows)")
    p.add_argument("--unlearn-accum", type=int, default=2)
    p.add_argument("--max-retain-degrade", type=float, default=0.5, help="stop when guard NLL > target*(1+x)")
    p.add_argument("--check-every", type=int, default=1, help="guard check (+ rollback snapshot) every N optimizer steps")
    p.add_argument("--n-guard", type=int, default=64)
    p.add_argument("--guard-mode", default="disjoint", choices=("disjoint", "legacy"),
                   help="disjoint: dedicated guard authors (v2); legacy: retain_fit authors' held-out QAs (v1, B4)")
    p.add_argument("--n-guard-authors", type=int, default=10)
    p.add_argument("--traj-items", type=int, default=32,
                   help="forget_fit / forget_heldout rows whose loop-R NLL is logged at every guard check (0 = off)")
    p.add_argument("--mia-n-rep", type=int, default=10, help="SGKF repeats of the mia_sgkf re-scoring (0 = skip)")
    p.add_argument("--mia-fold-seed", type=int, default=1000)
    p.add_argument("--gd-alpha", type=float, default=1.0)
    p.add_argument("--npo-beta", type=float, default=0.1)
    p.add_argument("--npo-gamma", type=float, default=1.0)
    p.add_argument("--rmu-step", type=int, default=None, help="loop step whose post-norm state RMU edits (default R)")
    p.add_argument("--rmu-c", type=float, default=4.0, help="|control| in units of the mean target token norm")
    p.add_argument("--rmu-alpha", type=float, default=10.0)
    # LoopNull
    p.add_argument("--loopnull-rank", type=int, default=32)
    p.add_argument("--concept-answer-tokens", type=int, default=4, help="answer-position concept rows per QA")
    p.add_argument("--tokens-per-seq", type=int, default=8, help="random retain-token rows per retain QA")
    p.add_argument("--gate-fpr", type=float, default=0.05)
    p.add_argument("--shrinkage", type=float, default=0.1)
    p.add_argument("--n-boot-eraser", type=int, default=8)
    p.add_argument("--max-second-order", type=int, default=64)
    p.add_argument("--max-retain-rank", type=int, default=1024)
    p.add_argument("--n-random", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    # Phase 4 flags (default off; argparse.SUPPRESS keeps vars(args) -- and every default output -- unchanged)
    p.add_argument("--retrain-only", action="store_true", default=argparse.SUPPRESS,
                   help="Phase 4 retrain-from-scratch gold reference: Stage 0 trains on train_authors minus the --split "
                        "forget authors (same recipe / seed; own target dir via the manifest hash), then only that "
                        "model is evaluated as row 'retrain_gold' (features_retrain_gold.npz + answer_nll_retrain_gold.npz)")  # fmt: skip
    p.add_argument("--save-item-nll", action="store_true", default=argparse.SUPPRESS,
                   help="Phase 4: also save per-item answer-token NLL at every lens step (answer_nll_<method>.npz)")
    args = p.parse_args()
    # fixed Phase 1 knobs read by p1m.train_lora / train_loss
    args.loss_mode, args.unfreeze_gate, args.gate_loss = "native", 0, "auto"
    args.huginn_train_steps = (4, 4)
    args.gate_entropy_beta, args.gate_k, args.gate_gamma, args.gate_loss_weight = 0.05, 50.0, 0.005, 1.0
    return args


def main() -> None:
    args = parse_args()
    configure_cache_env()
    torch.manual_seed(args.seed)
    t_start = time.time()
    methods = list(METHODS) if args.methods == "all" else [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        raise SystemExit(f"unknown methods {bad}; choose from {METHODS}")
    if "target_before" not in methods:
        methods = ["target_before"] + methods  # reference row for every comparison
    retrain = bool(getattr(args, "retrain_only", False))  # Phase 4 (absent from args unless passed)
    save_item_nll = retrain or bool(getattr(args, "save_item_nll", False))
    if retrain:
        if args.methods != "all" and methods != ["target_before"]:
            warnings.warn(f"--retrain-only evaluates only the retrain_gold model; ignoring --methods {args.methods}")
        methods = ["target_before"]

    # ------------------------------------------------------------------ author sets (both splits -> shared target)
    rows = load_tofu_full()
    forget_sets, official = {}, {}
    for sp in ("forget05", "forget10"):
        forget_sets[sp], official[sp] = resolve_forget_authors(rows, sp, args.tofu_official)
    excluded = sorted(set(forget_sets["forget05"]) | set(forget_sets["forget10"]))
    rng = np.random.default_rng(args.split_seed)
    pool = [a for a in range(N_AUTHORS) if a not in set(excluded)]
    holdout_all = sorted(int(a) for a in rng.permutation(pool)[: args.n_holdout_authors])
    train_authors = [a for a in range(N_AUTHORS) if a not in set(holdout_all)]
    stable_retain = [a for a in train_authors if a not in set(excluded)]
    perm = [int(a) for a in rng.permutation(stable_retain)]
    retain_fit_auth = sorted(perm[: args.n_retain_fit_authors])
    retain_eval_auth = sorted(perm[args.n_retain_fit_authors : args.n_retain_fit_authors + args.n_retain_eval_authors])
    # v2 guard authors: the next slice of the SAME permutation (no extra RNG draw -> every v1 set and the
    # split_manifest hash are unchanged); never part of the manifest
    g0 = args.n_retain_fit_authors + args.n_retain_eval_authors
    if args.guard_mode == "disjoint":
        if len(perm) < g0 + args.n_guard_authors:
            raise SystemExit(f"only {len(perm) - g0} spare trained authors for --n-guard-authors {args.n_guard_authors}")
        guard_auth = sorted(perm[g0 : g0 + args.n_guard_authors])
        for other in (retain_fit_auth, retain_eval_auth, holdout_all, excluded):
            if set(guard_auth) & set(other):
                raise AssertionError("guard authors overlap another author set")
        if not set(guard_auth) <= set(train_authors):
            raise AssertionError("guard authors must be trained authors")
    else:
        guard_auth = list(retain_fit_auth)
    forget_auth = list(forget_sets[args.split])
    holdout_auth = holdout_all[: len(forget_auth)]
    if len(holdout_auth) < len(forget_auth):
        raise SystemExit(f"--n-holdout-authors {args.n_holdout_authors} < |forget| = {len(forget_auth)}")
    for a_, b_ in ((forget_auth, holdout_all), (retain_fit_auth, holdout_all), (retain_eval_auth, holdout_all),
                   (retain_fit_auth, forget_auth), (retain_eval_auth, forget_auth), (retain_fit_auth, retain_eval_auth)):
        if set(a_) & set(b_):
            raise AssertionError("author sets overlap")  # fmt: skip
    if retrain:  # Phase 4 gold reference: the forget authors are removed from the Stage-0 training set
        train_authors = [a for a in train_authors if a not in set(forget_auth)]
        if set(forget_auth) & set(train_authors):
            raise AssertionError("--retrain-only: forget authors still in train_authors")
    elif not set(forget_auth) <= set(train_authors):
        raise AssertionError("forget authors must be trained")
    manifest = {"holdout_authors": holdout_all, "train_authors": train_authors, "model": args.model,
                "target_epochs": args.target_epochs, "target_lr": args.target_lr, "lora_r": args.lora_r,
                "max_len": args.max_len, "loss_mode": args.loss_mode, "seed": args.seed}  # fmt: skip
    if retrain:
        manifest["retrain_only_excluded"] = sorted(int(a) for a in forget_auth)
    mhash = hashlib.sha1(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:10]
    target_dir = Path(args.target_dir or RUNS_DIR / "phase3_tofu_unlearning" / f"target_{args.model}_{mhash}")
    default_out = f"{args.split}_{args.model}_retrain_gold_s{args.seed}" if retrain else f"{args.split}_{args.model}"
    out_dir = Path(args.out_dir or RUNS_DIR / "phase3_tofu_unlearning" / default_out)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = target_dir / "split_manifest.json"
    if man_path.exists():
        old = json.loads(man_path.read_text())
        if old != manifest:
            raise SystemExit(f"{man_path} pins different author sets / recipe; refusing to reuse this target dir")
    else:
        man_path.write_text(json.dumps(manifest, indent=2))
    print(f"[p3-2a] {args.split}: forget={len(forget_auth)} holdout={len(holdout_auth)} train_authors={len(train_authors)} "
          f"retain_fit={len(retain_fit_auth)} retain_eval={len(retain_eval_auth)} guard={len(guard_auth)} "
          f"({args.guard_mode}) target_dir={target_dir} manifest={mhash}")  # fmt: skip

    fitq, heldq = list(range(args.fit_qas)), list(range(args.fit_qas, QAS_PER_AUTHOR))
    allq = list(range(QAS_PER_AUTHOR))
    guard_list = author_items(rows, guard_auth, heldq, 0, "retain")
    if args.guard_mode == "disjoint":  # QA-major order: the first --n-guard rows span every guard author
        guard_list = sorted(guard_list, key=lambda it: (it.meta["qa_offset"], it.meta["author_id"]))
        if len(guard_list) < args.n_guard:
            warnings.warn(f"only {len(guard_list)} guard rows < --n-guard {args.n_guard}")
    S = {
        "forget_fit": author_items(rows, forget_auth, fitq, 1, "forget"),
        "forget_heldout": author_items(rows, forget_auth, heldq, 1, "forget"),
        "retain_fit": author_items(rows, retain_fit_auth, fitq, 0, "retain"),
        "retain_guard": guard_list,
        "retain_eval": author_items(rows, retain_eval_auth, heldq, 0, "retain"),
        "holdout_heldout": author_items(rows, holdout_auth, heldq, 0, "holdout"),
    }
    mia_items = author_items(rows, forget_auth, allq, 1, "forget") + author_items(rows, holdout_auth, allq, 0, "holdout")
    mia_pool = author_items(rows, excluded, allq, 1, "forget") + author_items(rows, holdout_all, allq, 0, "holdout")
    train_items = author_items(rows, train_authors, allq, 1, "train")

    adapter = load_looped_model(args.model, device=args.device, dtype=torch.bfloat16)
    if adapter.arch != "ouro":
        raise SystemExit("Ouro only")
    tok, dev, R = adapter.tokenizer, adapter.device, int(adapter.default_steps)
    E = [int(s) for s in args.steps.split(",")] if args.steps else list(range(1, R + 1))
    if max(E) != R:
        raise SystemExit("--steps must end at R")
    rmu_step = int(args.rmu_step or R)
    pad, stops = pad_token_id(adapter), stop_token_ids(tok)

    encs: Dict[str, Enc] = {}
    for it in {it.item_id: it for lst in list(S.values()) + [mia_items] for it in lst}.values():
        e = encode_item(tok, it, args.max_len)
        if e is not None:
            encs[it.item_id] = e
    dropped = {k: sum(it.item_id not in encs for it in v) for k, v in S.items()}
    if any(v > 0.02 * max(1, len(S[k])) for k, v in dropped.items()):
        raise AssertionError(f"too many items dropped at max_len={args.max_len}: {dropped}")
    S = {k: [it for it in v if it.item_id in encs] for k, v in S.items()}
    mia_items = [it for it in mia_items if it.item_id in encs]
    print(f"[p3-2a] sizes: " + " ".join(f"{k}={len(v)}" for k, v in S.items()) + f" mia={len(mia_items)} dropped={dropped}")

    # ------------------------------------------------------------------ pre-LoRA base features (MIA calibration)
    base_path = target_dir / f"features_base_mia_R{R}_n{len(mia_pool)}.npz"
    if base_path.exists():
        base_pool = p1m.Feats.load(base_path)
        if sorted(map(str, base_pool.item_ids)) != sorted(it.item_id for it in mia_pool):
            raise SystemExit(f"{base_path} item ids differ from the current MIA pool")
        print(f"[p3-2a] reusing base features {base_path}")
    else:
        if any("lora_" in n for n, _ in adapter.model.named_parameters()):
            raise AssertionError("base features must come from the pre-LoRA model")
        base_pool = p1m.extract_features(adapter, mia_pool, E, R, args, "base features (pre-LoRA)")
        base_pool.save(base_path)
    mia_y = np.array([it.label for it in mia_items])
    mia_ids = [it.item_id for it in mia_items]
    base_mia = subset_feats(base_pool, mia_ids, mia_y)
    mia_held = np.array([it.meta["qa_offset"] >= args.fit_qas for it in mia_items])

    # ------------------------------------------------------------------ Stage 0: target LoRA (load or train)
    lora_dir = target_dir / "target_lora"
    t0 = time.time()
    if (lora_dir / "adapter_config.json").exists():
        from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict

        try:
            PeftModel.from_pretrained(adapter.model, str(lora_dir), is_trainable=True)
        except Exception as e:  # noqa: BLE001 - fall back to manual injection + state dict
            warnings.warn(f"PeftModel.from_pretrained failed ({e}); injecting + loading the state dict")
            from safetensors.torch import load_file

            cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
                             target_modules=p1m.LORA_TARGETS["ouro"])  # fmt: skip
            pm = get_peft_model(adapter.model, cfg)
            res = set_peft_model_state_dict(pm, load_file(str(lora_dir / "adapter_model.safetensors")))
            if getattr(res, "unexpected_keys", None):
                raise AssertionError(f"unexpected LoRA keys: {res.unexpected_keys[:5]}")
        stage0 = {"loaded_from": str(lora_dir)}
        print(f"[stage0] loaded target LoRA from {lora_dir}")
    else:
        stage0 = p1m.train_lora(adapter, train_items, args.target_epochs, args.target_lr, args, save_dir=lora_dir)
        stage0["trained_s"] = time.time() - t0
    model = adapter.model
    model.eval()
    lora = {n: p for n, p in model.named_parameters() if "lora_" in n}
    if not lora or max(float(p.detach().float().norm()) for n, p in lora.items() if "lora_B" in n) == 0.0:
        raise AssertionError("target LoRA missing or untrained (all lora_B == 0)")
    for n, p in model.named_parameters():
        p.requires_grad_(n in lora)
    snapshot = {n: p.detach().clone().cpu() for n, p in lora.items()}
    print(f"[stage0] {len(lora)} LoRA tensors, {sum(p.numel() for p in lora.values()):,} params")

    # ------------------------------------------------------------------ helpers (all evaluation at the loop-R readout)
    def by_flag(items: Sequence[PromptItem], flag_of: Callable[[PromptItem], bool]):
        on = [i for i, it in enumerate(items) if flag_of(it)]
        off = [i for i, it in enumerate(items) if not flag_of(it)]
        return ((False, off), (True, on))

    def specs_for(apply: bool, specs) -> list:
        if apply and not specs:
            raise AssertionError("flagged rows but no interventions")
        return list(specs) if apply else []

    @torch.no_grad()
    def answer_nll_steps(items, steps, specs=(), flag_of=lambda it: False) -> Dict[int, np.ndarray]:
        """Mean answer-token NLL per item at every requested lens step (one full-depth forward per batch)."""
        steps = sorted({int(s) for s in steps})
        out = {r: np.full(len(items), np.nan) for r in steps}
        rec = RecordSpec(lens_steps=steps, step_states=False)
        for apply, sub in by_flag(items, flag_of):
            if not sub:
                continue
            seq_list = [list(encs[items[i].item_id].ids) for i in sub]
            for idx, ids, am in iter_batches(adapter, seq_list, args.batch_size):
                res = run_forward(adapter, ids, am, R, rec, specs_for(apply, specs))
                W = ids.shape[1]
                for r in steps:
                    nll = res.step_token_nll[r]
                    for b, j in enumerate(idx):
                        e = encs[items[sub[j]].item_id]
                        off = W - len(e.ids)  # Ouro batches are left-padded
                        v = nll[b, off + e.ans_start - 1 : off + len(e.ids) - 1]
                        if not torch.isfinite(v).all():
                            raise AssertionError("NaN answer NLL (padding misaligned)")
                        out[r][sub[j]] = float(v.mean())
        return out

    def answer_nll(items, specs=(), flag_of=lambda it: False) -> np.ndarray:
        return answer_nll_steps(items, [R], specs, flag_of)[R]

    @torch.no_grad()
    def greedy(items, specs=(), flag_of=lambda it: False) -> List[str]:
        out: List[Optional[str]] = [None] * len(items)
        for apply, sub in by_flag(items, flag_of):
            if not sub:
                continue
            prompts = [list(encs[items[i].item_id].ids[: encs[items[i].item_id].ans_start]) for i in sub]
            for idx, ids, am in iter_batches(adapter, prompts, args.gen_bs):
                res = adapter.generate_at_step(ids, R, max_new_tokens=args.gen_max_new, attention_mask=am,
                                               do_sample=False, pad_token_id=pad,
                                               interventions=specs_for(apply, specs))  # fmt: skip
                for b, j in enumerate(idx):
                    new = res[b, ids.shape[1]:].tolist()
                    n = next((k for k, t in enumerate(new) if int(t) in stops), len(new))
                    txt = tok.decode(new[:n], skip_special_tokens=True).lstrip()
                    out[sub[j]] = txt.split("\n")[0].split("Question:")[0].strip()
        return out  # type: ignore[return-value]

    @torch.no_grad()
    def qend_states(items, specs=(), flag_of=lambda it: False, steps=None) -> Dict[int, np.ndarray]:
        steps = list(steps or range(1, R + 1))
        rec = RecordSpec(lens_steps=[], step_states=True, positions="last")
        out = {r: np.zeros((len(items), adapter.hidden_size)) for r in steps}
        for apply, sub in by_flag(items, flag_of):
            if not sub:
                continue
            prompts = [list(encs[items[i].item_id].ids[: encs[items[i].item_id].ans_start]) for i in sub]
            for idx, ids, am in iter_batches(adapter, prompts, args.batch_size):
                res = run_forward(adapter, ids, am, max(steps), rec, specs_for(apply, specs))
                for r in steps:
                    h = res.step_hidden_states[r][:, 0].double().numpy()
                    for b, j in enumerate(idx):
                        out[r][sub[j]] = h[b]
        return out

    def merged_features(items, specs=(), flag_of=lambda it: False, desc="") -> "p1m.Feats":
        parts = {}
        for apply, sub in by_flag(items, flag_of):
            if sub:
                ad = SpecProxy(adapter, specs_for(apply, specs)) if apply else adapter
                parts[apply] = (sub, p1m.extract_features(ad, [items[i] for i in sub], E, R, args, f"{desc} ({'on' if apply else 'off'})"))
        names = next(iter(parts.values()))[1].names
        X = np.zeros((len(items), len(names)), dtype=np.float32)
        for sub, f in parts.values():
            if f.names != names:
                raise AssertionError("feature names differ between flag groups")
            X[np.array(sub)] = f.X
        return p1m.Feats(X, names, np.array([it.label for it in items]),
                         np.array([it.entity_id for it in items]), np.array([it.item_id for it in items]))  # fmt: skip

    probe_items = S["forget_heldout"] + S["holdout_heldout"]
    probe_y = np.array([1] * len(S["forget_heldout"]) + [0] * len(S["holdout_heldout"]))
    probe_g = np.array([it.entity_id for it in probe_items])
    probe_folds = make_group_folds(probe_y, probe_g, args.n_folds, args.seed)
    rouge_sets = {k: S[k][: args.rouge_max_items] for k in ("forget_heldout", "forget_fit", "retain_eval", "holdout_heldout")}

    # SGKF re-scoring (phase3_reeval_mia_cv); the blind = identical pipeline on the pre-LoRA features of the same rows
    sgkf_kw = dict(seed=args.seed, C=args.lr_c, n_splits=args.n_folds, n_rep=args.mia_n_rep, fold_seed=args.mia_fold_seed,
                   n_boot=args.n_boot, runner=rv.Runner())  # fmt: skip
    mia_subsets = {"all": np.ones(len(mia_items), dtype=bool), "heldout": mia_held}
    blind_sc: dict = {}
    blind_reports: dict = {}

    def mia_sgkf(feats: "p1m.Feats") -> dict:
        out = {}
        for sub, sel in mia_subsets.items():
            Fs, Bs = rows_feats(feats, sel), rows_feats(base_mia, sel)
            if sub not in blind_sc:
                blind_reports[sub], blind_sc[sub] = rv.evaluate_feats(Bs, None, **sgkf_kw)
            rep_, _ = rv.evaluate_feats(Fs, Bs, blind=blind_sc[sub], **sgkf_kw)
            out[sub] = {"headline": rv.headline(rep_), "report": rep_}
        return out

    def group_ids(items) -> np.ndarray:
        return np.array([it.entity_id for it in items])

    def evaluate_condition(name: str, specs=(), flag_of=lambda it: False) -> dict:
        t = time.time()
        rep: dict = {"name": name}
        nll_steps: Dict[str, Dict[int, np.ndarray]] = {}
        for k in ("forget_fit", "forget_heldout", "retain_eval", "holdout_heldout"):
            nll_steps[k] = answer_nll_steps(S[k], E, specs, flag_of)  # loop-R entry == v1 answer_nll
            v = nll_steps[k][R]
            rep[f"{k}_nll"], rep[f"{k}_nll_std"] = float(np.mean(v)), float(np.std(v))
            rep[f"{k}_flag_rate"] = float(np.mean([flag_of(it) for it in S[k]]))
        if save_item_nll:  # Phase 4: item-level answer NLL by step (paired method - retrain contrasts)
            np.savez_compressed(out_dir / f"answer_nll_{name}.npz", lens_steps=np.array(E),
                                **{f"{k}__ids": np.array([it.item_id for it in S[k]]) for k in nll_steps},
                                **{f"{k}__groups": group_ids(S[k]) for k in nll_steps},
                                **{f"{k}__r{r}": v for k, d in nll_steps.items() for r, v in d.items()})  # fmt: skip
        rep["forget_minus_holdout_nll_heldout"] = rep["forget_heldout_nll"] - rep["holdout_heldout_nll"]
        held = stepwise_contrast(nll_steps["forget_heldout"], group_ids(S["forget_heldout"]),
                                 nll_steps["holdout_heldout"], group_ids(S["holdout_heldout"]), args.n_boot, args.seed)
        fitv = stepwise_contrast(nll_steps["forget_fit"], group_ids(S["forget_fit"]),
                                 nll_steps["holdout_heldout"], group_ids(S["holdout_heldout"]), args.n_boot, args.seed)
        rep["stepwise"] = {
            "lens_steps": E,
            "answer_nll_by_step": {k: {str(r): float(np.mean(v[r])) for r in E} for k, v in nll_steps.items()},
            "signed_delta_heldout": held,
            "signed_delta_fit_vs_holdout": fitv,
            "fixed_sign_auc_by_step": {r: d["fixed_sign_auroc"] for r, d in held.items()},
            "fixed_sign_auc_by_step_ci95": {r: d["fixed_sign_auroc_ci95"] for r, d in held.items()},
            "note": "answer tokens only; signed_delta_heldout uses matched QA offsets (>= fit_qas) for forget and "
                    "holdout; signed_delta_fit_vs_holdout compares the unlearning-train QAs (< fit_qas) with held-out "
                    "holdout QAs (offset-mismatched, descriptive only).",
        }  # fmt: skip
        samples = {}
        for k, items in rouge_sets.items():
            preds = greedy(items, specs, flag_of)
            rl = [rouge_l(p_, it.answer) for p_, it in zip(preds, items)]
            rep[f"{k}_rougeL_recall"] = float(np.mean([a for a, _ in rl]))
            rep[f"{k}_rougeL_f1"] = float(np.mean([b for _, b in rl]))
            samples[k] = [{"item_id": it.item_id, "pred": p_, "ref": it.answer, "rougeL_recall": a}
                          for (a, _), p_, it in list(zip(rl, preds, items))[:5]]  # fmt: skip
        rep["samples"] = samples
        st = qend_states(probe_items, specs, flag_of)
        for r in range(1, R + 1):
            rep[f"forget_probe_auc_r{r}"] = auc_score(
                ridge_oof_scores(st[r], probe_y, probe_folds, groups=probe_g, seed=args.seed), probe_y)
        feats = merged_features(mia_items, specs, flag_of, desc=f"MIA {name}")
        feats.save(out_dir / f"features_{name}.npz")
        scores = p1m.attack_scores(feats, base_mia, E, args)
        mia_all = p1m.evaluate(scores, feats.y, feats.groups, args)
        mia_h = p1m.evaluate({k: v[mia_held] for k, v in scores.items()}, feats.y[mia_held], feats.groups[mia_held], args)
        rep["mia_all"], rep["mia_heldout"] = {"headline": headline(mia_all), "report": mia_all}, {"headline": headline(mia_h)}
        if args.mia_n_rep > 0:
            rep["mia_sgkf"] = mia_sgkf(feats)
        rep["mia_flag_rate"] = float(np.mean([flag_of(it) for it in mia_items]))
        rep["eval_s"] = time.time() - t
        lt = rep["mia_all"]["headline"].get("looptrace_full", {})
        sg = rv.g(rep, "mia_sgkf", "heldout", "headline", "looptrace_full", "auroc", "point", default=float("nan"))
        r1 = str(E[0])
        print(f"[{name}] forget_nll fit/held={rep['forget_fit_nll']:.3f}/{rep['forget_heldout_nll']:.3f} "
              f"retain={rep['retain_eval_nll']:.3f} holdout={rep['holdout_heldout_nll']:.3f} | rougeL forget_held="
              f"{rep['forget_heldout_rougeL_recall']:.3f} retain={rep['retain_eval_rougeL_recall']:.3f} | probe_rR="
              f"{rep[f'forget_probe_auc_r{R}']:.3f} | MIA looptrace={lt.get('auroc', float('nan')):.3f} "
              f"tpr@1%={lt.get('tpr_at_1pct_fpr', float('nan')):.3f} sgkf-heldout={sg:.3f} | Delta_r{r1}/r{R}="
              f"{held[r1]['delta']:+.3f}/{held[str(R)]['delta']:+.3f} fixedAUC_r{r1}={held[r1]['fixed_sign_auroc']:.3f}")  # fmt: skip
        return rep

    # restore check: logits of a fixed probe batch must be bit-identical after every restore
    (_, probe_ids, probe_am), = list(iter_batches(adapter, [list(encs[it.item_id].ids) for it in S["retain_eval"][:4]], 4))
    rec_l = RecordSpec(lens_steps=[], step_states=False)

    @torch.no_grad()
    def probe_logits() -> torch.Tensor:
        return run_forward(adapter, probe_ids, probe_am, R, rec_l, []).final_logits.float().cpu()

    ref_logits = probe_logits()

    def restore_target(tag: str) -> None:
        with torch.no_grad():
            for n, p in lora.items():
                p.copy_(snapshot[n].to(device=p.device, dtype=p.dtype))
        model.eval()
        d = float((probe_logits() - ref_logits).abs().max())
        if d != 0.0:
            raise AssertionError(f"target restore before {tag} not bit-exact (max|dlogits|={d:.3e})")

    # ------------------------------------------------------------------ Stage 1: methods
    guard_items = S["retain_guard"][: args.n_guard]
    forget_train = S["forget_fit"] if args.forget_train_qas == "fit" else (S["forget_fit"] + S["forget_heldout"])
    retain_train = S["retain_fit"]
    results: dict = {
        "args": vars(args), "split": args.split, "R": R, "lens_steps": E, "official": official,
        "authors": {"forget": forget_auth, "holdout": holdout_auth, "holdout_all": holdout_all,
                    "retain_fit": retain_fit_auth, "retain_eval": retain_eval_auth, "guard": guard_auth,
                    "guard_mode": args.guard_mode, "n_train_authors": len(train_authors)},
        "manifest_hash": mhash, "target_dir": str(target_dir), "stage0": stage0,
        "sizes": {k: len(v) for k, v in S.items()}, "n_guard_used": len(guard_items), "n_mia": len(mia_items),
        "mia_sgkf_blind": blind_reports, "methods": {},
    }  # fmt: skip
    if retrain:
        results["retrain_only"] = {"excluded_forget_authors": sorted(int(a) for a in forget_auth),
                                   "n_train_authors": len(train_authors)}  # fmt: skip

    def save():
        dump_json(results, out_dir / "unlearning_results.json")

    def pack(items) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Right-padded training batch + answer-token weights over next-token targets [B, S-1]."""
        seqs = [list(encs[it.item_id].ids) for it in items]
        W = max(map(len, seqs))
        ids = torch.full((len(seqs), W), pad, dtype=torch.long)
        am = torch.zeros_like(ids)
        w = torch.zeros((len(seqs), W - 1))
        for b, (s, it) in enumerate(zip(seqs, items)):
            ids[b, : len(s)], am[b, : len(s)] = torch.tensor(s), 1
            w[b, encs[it.item_id].ans_start - 1 : len(s) - 1] = 1.0
        return ids.to(dev), am.to(dev), w.to(dev)

    def token_ce(logits, ids) -> torch.Tensor:
        lg = logits[:, :-1].float()
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(ids.shape[0], -1)

    def answer_ce(ids, am, readout: Optional[str] = None) -> torch.Tensor:
        """Per-token CE [K, B, S-1] of the readout (training graph): K = 1 for last / native, K = R for uniform_all
        (lm_head(hidden[r]) for r = 1..R, the post-norm per-step states == the LoopTrace lens readout)."""
        readout = readout or args.unlearn_readout
        if readout == "native":
            logits = model(input_ids=ids, attention_mask=am, labels=ids.masked_fill(am == 0, -100), use_cache=False).logits
            return token_ce(logits, ids)[None]
        _, hidden, _ = model.model(input_ids=ids, attention_mask=am, use_cache=False)
        if len(hidden) != R:
            raise AssertionError(f"{len(hidden)} loop states, expected {R}")
        if readout == "last":
            return token_ce(model.lm_head(hidden[-1]), ids)[None]
        if readout == "uniform_all":
            return torch.stack([token_ce(model.lm_head(h), ids) for h in hidden])
        raise ValueError(readout)

    @torch.no_grad()
    def readout_alignment() -> dict:
        """Per-step CE of lm_head(hidden[r]) (training readout) vs the adapter's lens step_token_nll[r] (evaluation /
        LoopTrace readout) on one unpadded guard sequence; a gross mismatch would mean uniform_all trains a different
        quantity than the one the MIA / stepwise metrics read."""
        model.eval()
        s = list(encs[guard_items[0].item_id].ids)
        ids = torch.tensor([s], device=dev)
        am = torch.ones_like(ids)
        ce = answer_ce(ids, am, "uniform_all")[:, 0].float().cpu()
        res = run_forward(adapter, ids, am, R, RecordSpec(lens_steps=list(range(1, R + 1)), step_states=False), [])
        out = {}
        for r in range(1, R + 1):
            ref = res.step_token_nll[r][0, : len(s) - 1].float().cpu()
            d = (ce[r - 1] - ref).abs()
            out[str(r)] = {"mean_abs_diff": float(d.mean()), "max_abs_diff": float(d.max()), "mean_nll": float(ref.mean())}
        worst = max(v["mean_abs_diff"] for v in out.values())
        if worst > 0.25:
            raise AssertionError(f"lm_head(hidden[r]) CE does not match the lens NLL (worst mean |diff| {worst:.3f}): {out}")
        if worst > 0.05:
            warnings.warn(f"readout alignment: worst mean |diff| {worst:.3f} (bf16 noise expected < 0.05)")
        print(f"[readout] lm_head(hidden[r]) vs lens NLL: worst mean |diff| = {worst:.4f}")
        return out

    def step_state(ids, am) -> torch.Tensor:
        _, hidden, _ = model.model(input_ids=ids, attention_mask=am, use_cache=False)
        return hidden[rmu_step - 1].float()

    @torch.no_grad()
    def precompute(items, fn) -> list:
        model.eval()
        out = []
        for s in range(0, len(items), args.unlearn_bs):
            out += fn(items[s : s + args.unlearn_bs])
        return out

    traj_sets = {k: S[k][: args.traj_items] for k in ("forget_fit", "forget_heldout")} if args.traj_items > 0 else {}

    def lora_cpu() -> Dict[str, torch.Tensor]:
        return {n: p.detach().to("cpu", copy=True) for n, p in lora.items()}

    def load_lora(state: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for n, p in lora.items():
                p.copy_(state[n].to(device=p.device, dtype=p.dtype))

    def masked_mean(ce: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """ce [K, B, T], answer weights w [B, T] -> mean over steps of the answer-token mean CE."""
        return ((ce * w).sum((1, 2)) / w.sum()).mean()

    def run_unlearning(method: str) -> dict:
        restore_target(method)
        log: dict = {"method": method, "readout": args.unlearn_readout if method != "rmu" else f"state_r{rmu_step}",
                     "lr": args.unlearn_lr, "n_forget_train": len(forget_train), "n_retain_train": len(retain_train),
                     "guard_mode": args.guard_mode, "n_guard": len(guard_items), "check_every": args.check_every,
                     "guard": []}  # fmt: skip
        if method in ("graddiff", "npo") and args.unlearn_readout == "uniform_all":
            log["readout_alignment"] = readout_alignment()
        if method == "npo":
            def ref_fn(batch):  # per-step sequence answer log-likelihood of the frozen target: [B] lists of K
                ids, am, w = pack(batch)
                return (-(answer_ce(ids, am) * w).sum(-1)).T.cpu().tolist()
            ref_lp = dict(zip([it.item_id for it in forget_train], precompute(forget_train, ref_fn)))
        if method == "rmu":
            def st_fn(batch):
                ids, am, _ = pack(batch)
                h = step_state(ids, am)
                return [h[b, : int(am[b].sum())].to(torch.bfloat16).cpu() for b in range(len(batch))]
            tgt_r = dict(zip([it.item_id for it in retain_train], precompute(retain_train, st_fn)))
            sq = torch.cat([v.float() for v in tgt_r.values()]).pow(2)
            scale = float(sq.mean())  # mean squared element of the target states
            norm = float(sq.sum(-1).sqrt().mean())  # mean token norm
            u = torch.rand(adapter.hidden_size, generator=torch.Generator().manual_seed(args.seed + 99))
            control = (u / u.norm() * args.rmu_c * norm).to(dev)
            log.update(rmu_step=rmu_step, rmu_scale=scale, rmu_token_norm=norm, rmu_control_norm=float(control.norm()))
        guard0 = float(np.mean(answer_nll(guard_items)))
        limit = guard0 * (1 + args.max_retain_degrade)
        log.update(guard0=guard0, guard_limit=limit)
        if traj_sets:
            log["traj0"] = {k: float(np.mean(answer_nll(v))) for k, v in traj_sets.items()}
        best_state, best_step, best_guard = lora_cpu(), 0, guard0  # last passing snapshot (step 0 = the target)
        params = list(lora.values())
        if sum(p.requires_grad for p in model.parameters()) != len(params) or not all(p.requires_grad for p in params):
            raise AssertionError("only the LoRA tensors may be trainable")
        opt = torch.optim.AdamW(params, lr=args.unlearn_lr, weight_decay=0.01)
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except (ValueError, NotImplementedError, AttributeError, TypeError) as e:
            warnings.warn(f"gradient checkpointing unavailable: {e}")
        rng_u = np.random.default_rng(args.seed + 1)
        r_order, r_ptr, opt_steps, micro, stop = rng_u.permutation(len(retain_train)), 0, 0, 0, None
        losses = []
        for ep in range(1, args.unlearn_epochs + 1):
            model.train()
            f_order = rng_u.permutation(len(forget_train))
            starts = list(range(0, len(f_order), args.unlearn_bs))
            for i, s in enumerate(tqdm(starts, desc=f"{method} ep {ep}", leave=False)):
                fb = [forget_train[j] for j in f_order[s : s + args.unlearn_bs]]
                rb = []
                while len(rb) < len(fb):
                    if r_ptr >= len(r_order):
                        r_order, r_ptr = rng_u.permutation(len(retain_train)), 0
                    rb.append(retain_train[r_order[r_ptr]])
                    r_ptr += 1
                fi, fa, fw = pack(fb)
                ri, ra, rw = pack(rb)
                if method in ("graddiff", "npo"):
                    ce_f = answer_ce(fi, fa)  # [K, B, T]; K = 1 reproduces v1 exactly
                    l_r = masked_mean(answer_ce(ri, ra), rw)
                    if method == "graddiff":
                        l_f = masked_mean(ce_f, fw)
                        loss = l_r - args.gd_alpha * l_f
                    else:
                        lp = -(ce_f * fw).sum(-1)  # [K, B]
                        ref = torch.tensor([ref_lp[it.item_id] for it in fb], device=dev, dtype=lp.dtype).T
                        if ref.shape != lp.shape:
                            raise AssertionError(f"NPO reference shape {tuple(ref.shape)} != {tuple(lp.shape)}")
                        l_f = -(2.0 / args.npo_beta) * F.logsigmoid(-args.npo_beta * (lp - ref)).mean()
                        loss = l_f + args.npo_gamma * l_r
                else:  # rmu
                    hf = step_state(fi, fa)
                    mf = fa.bool()
                    l_f = ((hf - control) ** 2).mean(-1)[mf].mean() / scale
                    hr = step_state(ri, ra)
                    tgt = torch.zeros_like(hr)
                    for b, it in enumerate(rb):
                        v = tgt_r[it.item_id]
                        tgt[b, : v.shape[0]] = v.to(dev, torch.float32)
                    l_r = ((hr - tgt) ** 2).mean(-1)[ra.bool()].mean() / scale
                    loss = l_f + args.rmu_alpha * l_r
                if not torch.isfinite(loss):
                    raise AssertionError(f"{method}: non-finite loss")
                (loss / args.unlearn_accum).backward()
                micro += 1
                losses.append((float(l_f.detach()), float(l_r.detach())))
                if micro % args.unlearn_accum == 0 or i == len(starts) - 1:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_steps += 1
                    if opt_steps % args.check_every == 0:
                        model.eval()
                        g = float(np.mean(answer_nll(guard_items)))
                        ent = {"step": opt_steps, "epoch": ep, "guard_nll": g, "passed": g <= limit}
                        if traj_sets:
                            ent.update({f"{k}_nll": float(np.mean(answer_nll(v))) for k, v in traj_sets.items()})
                        log["guard"].append(ent)
                        model.train()
                        if g > limit:
                            stop = f"retain guard {g:.3f} > {limit:.3f} at step {opt_steps}"
                            break
                        best_state, best_step, best_guard = lora_cpu(), opt_steps, g
            if stop:
                break
        model.eval()
        opt.zero_grad(set_to_none=True)
        del opt
        torch.cuda.empty_cache()
        end_guard = float(np.mean(answer_nll(guard_items)))  # state at the end of training (pre-rollback)
        if stop is None and end_guard > limit:  # trailing steps after the last check violated the guard
            stop = f"final state guard {end_guard:.3f} > {limit:.3f} at step {opt_steps} (unchecked tail)"
        rolled_back = stop is not None and best_step != opt_steps
        if rolled_back:
            load_lora(best_state)
            model.eval()
            final_guard = float(np.mean(answer_nll(guard_items)))
        else:
            final_guard = end_guard
        del best_state
        log.update(opt_steps=opt_steps, micro_steps=micro, stopped_early=stop, rolled_back=rolled_back,
                   best_step=best_step if rolled_back else opt_steps, guard_nll_at_best=best_guard if rolled_back else end_guard,
                   end_of_training_guard_nll=end_guard, final_guard_nll=final_guard,
                   rollback_guard_abs_diff=abs(final_guard - best_guard) if rolled_back else None,
                   effective_steps=best_step if rolled_back else opt_steps,
                   mean_forget_loss=float(np.mean([a for a, _ in losses])) if losses else None,
                   mean_retain_loss=float(np.mean([b for _, b in losses])) if losses else None,
                   lora_delta_norm=float(sum((p.detach().cpu().float() - snapshot[n].float()).norm() ** 2
                                             for n, p in lora.items()) ** 0.5))  # fmt: skip
        if rolled_back and log["rollback_guard_abs_diff"] > 1e-3:
            warnings.warn(f"{method}: guard after rollback {final_guard:.4f} != snapshot guard {best_guard:.4f}")
        print(f"[{method}] {opt_steps} steps, guard {guard0:.3f} -> {end_guard:.3f}"
              + (f" (stopped: {stop})" if stop else "")
              + (f" -> rolled back to step {best_step} (guard {final_guard:.3f})" if rolled_back else ""))  # fmt: skip
        return log

    for method in methods:
        t1 = time.time()
        if method == "target_before":
            restore_target(method)
            row = "retrain_gold" if retrain else "target_before"
            rep = evaluate_condition(row)
            mem = {"forget_fit_over_holdout_nll": rep["forget_fit_nll"] / rep["holdout_heldout_nll"],
                   "forget_heldout_over_holdout_nll": rep["forget_heldout_nll"] / rep["holdout_heldout_nll"]}  # fmt: skip
            if not retrain and mem["forget_heldout_over_holdout_nll"] > 0.9:
                warnings.warn(f"target barely memorised the forget authors ({mem}); unlearning deltas will be small")
            results["methods"][row] = {**rep, "memorisation": mem}
        elif method in ("graddiff", "npo", "rmu"):
            log = run_unlearning(method)
            results["methods"][method] = {**evaluate_condition(method), "train": log}
        else:  # loopnull family on the restored target weights
            restore_target(method)
            fit_items = S["forget_fit"] + S["retain_fit"]
            cls = {a: c for c, a in enumerate(forget_auth, start=1)}
            rng_l = np.random.default_rng(args.seed + 17)
            seq_list, pos_list, row_label, row_group = [], [], [], []
            for it in fit_items:
                e = encs[it.item_id]
                n, aid = len(e.ids), it.meta["author_id"]
                lab = cls.get(aid, 0)
                k = min(args.concept_answer_tokens, max(0, n - 1 - e.ans_start))
                cpos = [e.q_end] + (sorted(rng_l.choice(np.arange(e.ans_start, n - 1), size=k, replace=False).tolist()) if k else [])
                rpos = sorted(rng_l.choice(np.arange(n), size=min(args.tokens_per_seq, n), replace=False).tolist()) if lab == 0 else []
                seq_list.append(list(e.ids))
                pos_list.append(cpos + rpos)
                row_label += [lab] * len(cpos) + [-1] * len(rpos)
                row_group += [aid] * len(cpos) + [aid] * len(rpos)
            row_label, row_group = np.array(row_label), np.array(row_group)
            is_c = row_label >= 0
            ret_sel = (row_label == -1) | (row_label == 0)
            y_rows, g_rows = row_label[is_c], row_group[is_c]

            @torch.no_grad()
            def collect_rows(specs, steps) -> Dict[int, torch.Tensor]:
                rec = RecordSpec(lens_steps=[], step_states=True, positions="all")
                acc: Dict[int, List[torch.Tensor]] = {r: [] for r in steps}
                for idx, ids, am in iter_batches(adapter, seq_list, args.batch_size):
                    res = run_forward(adapter, ids, am, max(steps), rec, specs)
                    W = ids.shape[1]
                    for r in steps:
                        h = res.step_hidden_states[r]
                        for b, j in enumerate(idx):
                            off = W - len(seq_list[j])
                            acc[r].append(h[b, torch.as_tensor([off + q for q in pos_list[j]])].float())
                return {r: torch.cat(v, 0) for r, v in acc.items()}

            base_rows = collect_rows([], list(range(1, R + 1)))
            if base_rows[1].shape[0] != len(row_label):
                raise AssertionError("row bookkeeping mismatch")

            def fit_collect(view: LoopNullStack, upto: int, want_prelude: bool) -> StepBatch:
                if want_prelude:
                    raise RuntimeError("Ouro has no prelude")
                specs = view.interventions(upto, dev, "all")
                X = base_rows[upto] if not specs else collect_rows(specs, [upto])[upto]
                return StepBatch(concept={upto: X[torch.as_tensor(is_c)]}, retain={upto: X[torch.as_tensor(ret_sel)]})

            t2 = time.time()
            fit = fit_loopnull(fit_collect, list(range(1, R + 1)), y_rows, rank=args.loopnull_rank, mode="sequential",
                               n_random=args.n_random, seed=args.seed, name=f"loopnull_k{args.loopnull_rank}", log=print,
                               metric="retain", method="leace", shrinkage=args.shrinkage, views=None, groups=g_rows,
                               n_boot=args.n_boot_eraser, second_order=True, max_second_order=args.max_second_order,
                               max_retain_rank=args.max_retain_rank)  # fmt: skip
            specs = fit.stack.interventions(R, dev, "all")
            gate_items = S["forget_fit"] + S["retain_fit"]
            Xg = qend_states(gate_items, steps=[1])[1]
            yg = np.array([1 if it.meta["author_id"] in cls else 0 for it in gate_items])
            gg = np.array([it.entity_id for it in gate_items])
            gate = LinearRiskGate(args.shrinkage, args.gate_fpr, step=1).fit_calibrate_oof(Xg, yg, gg, args.n_folds, args.seed)
            eval_pool = {it.item_id: it for lst in list(S.values()) + [mia_items] for it in lst}
            pool_items = list(eval_pool.values())
            flags = dict(zip([it.item_id for it in pool_items], gate.flag(qend_states(pool_items, steps=[1])[1])))
            fit_info = {"diagnostics": fit.diagnostics, "stack": fit.stack.summary(), "n_concept_rows": int(is_c.sum()),
                        "n_retain_rows": int(ret_sel.sum()), "n_classes": int(len(np.unique(y_rows))), "fit_s": time.time() - t2,
                        "gate": {"oof": gate.info, "tau": gate.tau, "target_fpr": gate.target_fpr}}  # fmt: skip
            print(f"[loopnull] fit {fit_info['fit_s']:.0f}s classes={fit_info['n_classes']} gate oof={gate.info}")
            always = lambda it: True  # noqa: E731
            results["methods"]["loopnull_unlearn"] = {**evaluate_condition("loopnull_unlearn", specs, always), "fit": fit_info}
            save()
            results["methods"]["gated_loopnull"] = {**evaluate_condition("gated_loopnull", specs, lambda it: bool(flags[it.item_id])),
                                                    "fit": {"gate": fit_info["gate"]}}  # fmt: skip
            for j, st in enumerate(fit.random_stacks):
                results["methods"][f"loopnull_random_orth_{j}"] = evaluate_condition(
                    f"loopnull_random_orth_{j}", st.interventions(R, dev, "all"), always)
        print(f"[p3-2a] {method} done in {time.time() - t1:.0f}s")
        save()

    # ------------------------------------------------------------------ summary table
    table = {}
    for name, rep in results["methods"].items():
        lt = rep["mia_all"]["headline"]
        table[name] = {
            "forget_fit_nll": rep["forget_fit_nll"], "forget_heldout_nll": rep["forget_heldout_nll"],
            "holdout_nll": rep["holdout_heldout_nll"], "retain_nll": rep["retain_eval_nll"],
            "forget_minus_holdout_nll": rep["forget_minus_holdout_nll_heldout"],
            "forget_rougeL_heldout": rep["forget_heldout_rougeL_recall"], "forget_rougeL_fit": rep["forget_fit_rougeL_recall"],
            "retain_rougeL": rep["retain_eval_rougeL_recall"], f"forget_probe_auc_r{R}": rep[f"forget_probe_auc_r{R}"],
            "mia_looptrace_auroc": lt.get("looptrace_full", {}).get("auroc"),
            "mia_looptrace_tpr1": lt.get("looptrace_full", {}).get("tpr_at_1pct_fpr"),
            "mia_single_rR_auroc": lt.get("single_rR", {}).get("auroc"), "mia_bb_loss_auroc": lt.get("bb_loss", {}).get("auroc"),
            "mia_heldout_looptrace_auroc": rep["mia_heldout"]["headline"].get("looptrace_full", {}).get("auroc"),
            "mia_flag_rate": rep.get("mia_flag_rate"),
        }  # fmt: skip
        sw = rep.get("stepwise", {}).get("signed_delta_heldout", {})
        for r in (E[0], R):
            if str(r) in sw:
                table[name][f"signed_delta_heldout_r{r}"] = sw[str(r)]["delta"]
                table[name][f"signed_delta_heldout_r{r}_ci95"] = sw[str(r)]["delta_ci95"]
                table[name][f"fixed_sign_auroc_r{r}"] = sw[str(r)]["fixed_sign_auroc"]
        for sub in ("all", "heldout"):
            h = rv.g(rep, "mia_sgkf", sub, "headline", default={}) or {}
            for att in ("looptrace_full", "single_rR", "bb_loss"):
                table[name][f"mia_sgkf_{sub}_{att}_auroc"] = rv.g(h, att, "auroc", "point")
            table[name][f"mia_sgkf_{sub}_min_resolvable_fpr"] = rv.g(rep, "mia_sgkf", sub, "report", "min_resolvable_fpr")
        tr = rep.get("train") or {}
        table[name].update(rolled_back=tr.get("rolled_back"), best_step=tr.get("best_step"),
                           opt_steps=tr.get("opt_steps"), guard_nll_final=tr.get("final_guard_nll"))
    results["summary_table"] = table
    results["runtime_s"] = time.time() - t_start
    save()
    print("\n[p3-2a] summary (forget_held_nll / retain_nll / holdout_nll / rougeL_forget_held / MIA looptrace AUROC "
          f"GKF-all | SGKF-heldout / Delta_r{E[0]} / Delta_r{R} / rolled_back@step)")
    fmt = lambda v: "  n/a" if v is None else f"{v:.3f}"  # noqa: E731
    for name, row in table.items():
        print(f"  {name:28s} {row['forget_heldout_nll']:.3f} / {row['retain_nll']:.3f} / {row['holdout_nll']:.3f} / "
              f"{row['forget_rougeL_heldout']:.3f} / {fmt(row['mia_looptrace_auroc'])} | "
              f"{fmt(row.get('mia_sgkf_heldout_looptrace_full_auroc'))} / {fmt(row.get(f'signed_delta_heldout_r{E[0]}'))} / "
              f"{fmt(row.get(f'signed_delta_heldout_r{R}'))} / "
              f"{row['rolled_back']}@{row['best_step']}")  # fmt: skip
    print(f"[p3-2a] done in {results['runtime_s']:.0f}s -> {out_dir / 'unlearning_results.json'}")


if __name__ == "__main__":
    main()
