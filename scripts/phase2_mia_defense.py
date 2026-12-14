#!/usr/bin/env python3
"""Phase 2C: training-time defenses against LoopTrace-MIA + the causal core-only test (TOFU, Phase 1 protocol).

Everything (TOFU split, LoRA recipe, training loop, feature extraction, attacks, cluster bootstrap) is the Phase 1
code of ``scripts/phase1_mia_k123.py``, imported read-only. The two hooks this script needs are installed by
replacing attributes of the *imported module object in this process only* (``p1m.train_loss``,
``p1m.get_peft_model``, ``p1m.get_parcae_peft_model``, ``p1m.LORA_TARGETS``); no Phase 1 file is modified and a
concurrently running Phase 1 job is unaffected.

--mode kl_gate_reg  (Ouro; Defense 2C)
    L = L_task + kl_weight * E_t[ KL( p_exit^FT(t) || p_exit^base(t) ) ]
    * L_task is Phase 1's ``train_loss`` unchanged (expected_exit / uniform_all / last_step / native, incl. the
      adaptive BCE gate loss that ``--gate-loss auto`` adds for uniform_all / last_step with an unfrozen gate);
      the FT gate logits are captured from that same forward by a forward hook on ``OuroModel`` (no second
      grad-enabled forward).
    * p_exit^base: per batch, ``torch.no_grad()`` + ``peft_model.disable_adapter()`` + ``OuroModel.eval()`` with
      ``model.model.early_exit_gate`` temporarily swapped for a frozen fp32 snapshot of the *pre-training* gate
      (taken before Phase 1 wraps the live gate in ``_Fp32Gate``, whose ``.float()`` converts the original module in
      place), restored in ``finally``. Every call asserts that the returned base gates equal ``frozen_gate(hidden)``
      (the swap really took effect) and the first call asserts KL ~ 0 (LoRA B = 0 at step 0 => FT == base).
    * Exit log-PDFs are computed in fp32 log space (logsigmoid), same PDF as ``ouro_exit_pdf``.
    * Utility logged per evaluated epoch: member / non-member / base NLL at r=R (from the extracted features),
      per-step NLL gaps, gate weight delta vs the snapshot, mean token exit-KL(FT || base) and mean expected exit
      step on the evaluation set (all / members / held-out non-members), mean training KL and task loss.

--mode parcae_core_only  (Parcae / BeNice; Recurrent Parameter Fraction Law)
    LoRA (same r / alpha / dropout / optimizer / schedule as Phase 1 K1) only on the recurrent core block's
    attention Linears: PEFT ``target_modules`` = regex ``(?:.*\\.)?transformer\\.core_block\\.\\d+\\.attn\\.(?:c_q|c_k|c_v|c_proj)``
    (fullmatch; Parcae MLPs use ``fc`` / ``proj``, so ``c_proj`` is attention only). Right after injection the
    script asserts: the set of LoRA-wrapped modules == every core attention c_q/c_k/c_v/c_proj of the model, zero
    prelude / coda / adapter modules wrapped, and every trainable tensor is a core LoRA tensor.

Base features are reused from the Phase 1 cache when the item ids / labels / step set match, else extracted (before
LoRA injection) into ``--out-dir``.

Usage:
  for G in 0 1; do for W in 0 1 5; do
    python scripts/phase2_mia_defense.py --mode kl_gate_reg --loss-mode expected_exit --unfreeze-gate $G --kl-weight $W
  done; done                                                     # same with --loss-mode uniform_all
  python scripts/phase2_mia_defense.py --mode parcae_core_only --model parcae-1.3b --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_mia_k123 as p1m  # noqa: E402  (read-only reuse)

from loop_privacy.config import RUNS_DIR, configure_cache_env  # noqa: E402
from loop_privacy.models import load_looped_model  # noqa: E402

MODES = ("kl_gate_reg", "parcae_core_only")
OURO_MODELS = ("ouro-1.4b", "ouro-2.6b", "ouro-1.4b-thinking", "ouro-2.6b-thinking")
PARCAE_MODELS = ("parcae-1.3b", "benice-1.3b", "parcae-770m")
CORE_TARGET_REGEX = r"(?:.*\.)?transformer\.core_block\.\d+\.attn\.(?:c_q|c_k|c_v|c_proj)"
CORE_NAME_RE = re.compile(r"transformer\.core_block\.\d+\.attn\.(?:c_q|c_k|c_v|c_proj)")
HEADLINE = ("bb_loss", "bb_minkpp20", "oracle_ref", "single_r1", "single_rR", "discrete_exit_only",
            "ft_exit_ft_loss3", "looptrace_full")  # fmt: skip

_ORIG_TRAIN_LOSS = p1m.train_loss
_ORIG_GET_PEFT_MODEL = p1m.get_peft_model
_ORIG_GET_PARCAE_PEFT_MODEL = p1m.get_parcae_peft_model
STATE: dict = {}


# ============================================================================================ exit-PDF helpers


def exit_logpdf(gates) -> torch.Tensor:
    """log p_exit [B, S, R] in fp32 from Ouro gate logits (list of R x [B, S, 1]); same PDF as ``ouro_exit_pdf``:
    p_i = lambda_i prod_{j<i}(1 - lambda_j) for i < R, p_R = prod_{j<R}(1 - lambda_j)."""
    g = torch.stack([x.squeeze(-1).float() for x in gates], dim=-1)
    log_lam, log_cont = F.logsigmoid(g), F.logsigmoid(-g)
    prev = F.pad(torch.cumsum(log_cont, dim=-1)[..., :-1], (1, 0))  # sum_{j<i} log(1 - lambda_j)
    return torch.cat([(log_lam + prev)[..., :-1], prev[..., -1:]], dim=-1)


def token_kl(lp_p: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per token over the exit-step axis."""
    return (lp_p.exp() * (lp_p - lp_q)).sum(-1)


def masked_mean(x: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
    w = am.to(x.dtype)
    return (x * w).sum() / w.sum().clamp_min(1.0)


def right_pad(seqs: list[list[int]], pad: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """Identical layout to ``phase1_mia_k123.train_loss`` (right padding, mask 1 on real tokens)."""
    lens = [len(s) for s in seqs]
    ids = torch.full((len(seqs), max(lens)), pad, dtype=torch.long, device=dev)
    am = torch.zeros_like(ids)
    for b, s in enumerate(seqs):
        ids[b, : lens[b]], am[b, : lens[b]] = torch.tensor(s, device=dev), 1
    return ids, am


class FrozenGate(torch.nn.Module):
    """Frozen fp32 snapshot of the pre-training ``early_exit_gate``; numerics mirror Phase 1's ``_Fp32Gate``
    (fp32 matmul, output cast to the input dtype), so at step 0 it is bit-identical to the live fp32 gate."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor]):
        super().__init__()
        self.register_buffer("weight", weight.detach().float().clone())
        self.register_buffer("bias", None if bias is None else bias.detach().float().clone())

    def forward(self, x):
        return F.linear(x.float(), self.weight, self.bias).to(x.dtype)


def gate_linear(gate: torch.nn.Module) -> torch.nn.Linear:
    """The Linear inside the live gate (Phase 1 ``_Fp32Gate`` keeps it as ``.lin``)."""
    lin = gate.lin if hasattr(gate, "lin") else gate
    if not isinstance(lin, torch.nn.Linear):
        raise TypeError(f"unexpected early_exit_gate type {type(gate).__name__}")
    return lin


@contextmanager
def base_model_view(adapter, peft_model, frozen_gate: Optional[FrozenGate]):
    """No-grad base model: LoRA disabled, eval mode, early_exit_gate -> frozen snapshot (if the live gate trains)."""
    core = adapter.model.model
    live_gate, was_training = core.early_exit_gate, core.training
    with torch.no_grad(), peft_model.disable_adapter():
        core.eval()
        if frozen_gate is not None:
            core.early_exit_gate = frozen_gate
        try:
            yield core
        finally:
            core.early_exit_gate = live_gate
            core.train(was_training)
    if core.early_exit_gate is not live_gate:
        raise RuntimeError("early_exit_gate was not restored after the base forward")


def base_exit_logpdf(adapter, peft_model, frozen_gate, ids, am, R: int) -> torch.Tensor:
    with base_model_view(adapter, peft_model, frozen_gate) as core:
        _, hidden, gates = core(input_ids=ids, attention_mask=am, use_cache=False)
        if len(gates) != R or len(hidden) != R:
            raise RuntimeError(f"base forward returned {len(gates)} gates / {len(hidden)} states, expected R={R}")
        if tuple(gates[0].shape) != (*ids.shape, 1) or tuple(hidden[0].shape[:2]) != tuple(ids.shape):
            raise RuntimeError(f"unexpected shapes: gate {tuple(gates[0].shape)}, hidden {tuple(hidden[0].shape)}")
        if frozen_gate is not None:  # the swap really took effect (OuroModel looks the gate up at call time)
            for h, g in zip(hidden, gates):
                if not torch.equal(g, frozen_gate(h)):
                    raise RuntimeError("base forward did not use the frozen base gate")
        return exit_logpdf(gates)


# ============================================================================================ patched Phase 1 hooks


def kl_train_loss(adapter, peft_model, seqs, pad, args, gate_loss):
    """Phase 1 ``train_loss`` + kl_weight * mean-token KL(p_exit^FT || p_exit^base) from the same forward."""
    st = STATE
    ids, am = right_pad(seqs, pad, adapter.device)
    lp_base = base_exit_logpdf(adapter, peft_model, st["frozen_gate"], ids, am, st["R"])
    cap: dict = {}

    def grab(module, inputs, output):
        cap.setdefault("gates", output[2])

    handle = adapter.model.model.register_forward_hook(grab)
    try:
        task = _ORIG_TRAIN_LOSS(adapter, peft_model, seqs, pad, args, gate_loss)
    finally:
        handle.remove()
    gates = cap.get("gates")
    if gates is None or len(gates) != st["R"] or tuple(gates[0].shape[:2]) != tuple(ids.shape):
        raise RuntimeError("could not capture the FT gate logits of the training forward")
    kl = masked_mean(token_kl(exit_logpdf(gates), lp_base), am)
    if st["calls"] == 0:
        st["kl_step0"] = float(kl.detach())
        if args.unfreeze_gate:
            lin = gate_linear(adapter.model.model.early_exit_gate)
            if not all(p.requires_grad for p in lin.parameters()):
                raise AssertionError("--unfreeze-gate 1 but the live gate is not trainable")
        if not st["kl_step0"] <= args.kl_step0_tol:
            raise AssertionError(f"step-0 exit KL {st['kl_step0']:.3e} > {args.kl_step0_tol} (base / FT misaligned)")
        print(f"[kl] step-0 exit KL {st['kl_step0']:.2e} (alignment check passed)", flush=True)
    st["calls"] += 1
    st["kl_sum"] += float(kl.detach())
    st["task_sum"] += float(task.detach())
    st["n"] += 1
    return task + args.kl_weight * kl if args.kl_weight > 0 else task


def logging_train_loss(adapter, peft_model, seqs, pad, args, gate_loss):
    """Phase 1 ``train_loss`` unchanged; only accumulates the per-epoch mean (core-only run)."""
    loss = _ORIG_TRAIN_LOSS(adapter, peft_model, seqs, pad, args, gate_loss)
    STATE["calls"] += 1
    STATE["task_sum"] += float(loss.detach())
    STATE["n"] += 1
    return loss


def capturing_get_peft_model(model, cfg):
    pm = _ORIG_GET_PEFT_MODEL(model, cfg)
    STATE["peft_model"] = pm
    return pm


def checked_parcae_peft_model(model, cfg):
    if cfg.target_modules != CORE_TARGET_REGEX:
        raise AssertionError(f"core-only run got target_modules={cfg.target_modules!r}")
    pm = _ORIG_GET_PARCAE_PEFT_MODEL(model, cfg)
    STATE["peft_model"] = pm
    STATE["trainable"] = verify_core_only(pm, STATE["expected_core"])
    print(f"[core-only] {STATE['trainable']['n_lora_modules']} LoRA modules, "
          f"{STATE['trainable']['trainable_param_count']:,} trainable params, all in transformer.core_block", flush=True)
    return pm


def verify_core_only(pm, expected_core: list[str]) -> dict:
    from peft.tuners.lora import LoraLayer

    wrapped = sorted(n.split("inner.", 1)[1] for n, m in pm.named_modules() if isinstance(m, LoraLayer))
    if set(wrapped) != set(expected_core):
        raise AssertionError(f"LoRA modules != core attention set: extra={sorted(set(wrapped) - set(expected_core))[:5]} "
                             f"missing={sorted(set(expected_core) - set(wrapped))[:5]}")  # fmt: skip
    by_region = {r: sum(n.startswith(f"transformer.{r}.") for n in wrapped) for r in ("prelude", "core_block", "coda")}
    if by_region["prelude"] or by_region["coda"] or not by_region["core_block"]:
        raise AssertionError(f"LoRA region counts {by_region}")
    train = [(n, p.numel()) for n, p in pm.named_parameters() if p.requires_grad]
    bad = [n for n, _ in train if "lora_" not in n or ".transformer.core_block." not in n]
    if not train or bad:
        raise AssertionError(f"trainable tensors outside core LoRA: {bad[:5]} (n_trainable={len(train)})")
    return {
        "trainable_param_count": int(sum(k for _, k in train)), "n_trainable_tensors": len(train),
        "n_lora_modules": len(wrapped), "lora_modules_by_region": by_region,
        "trainable_module_names_sample": wrapped[:8], "trainable_param_names_sample": [n for n, _ in train[:6]],
    }  # fmt: skip


def lora_budget(model, r: int) -> dict:
    """LoRA parameter counts of the Phase 1 full target set vs the core-only set (recurrent parameter fraction)."""
    suffixes = tuple(p1m.PARCAE_LORA_TARGETS)
    full, core = {}, {}
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in suffixes:
            k = r * (m.in_features + m.out_features)
            region = n.split(".")[1] if n.startswith("transformer.") else "other"
            full[region] = full.get(region, 0) + k
            if CORE_NAME_RE.fullmatch(n):
                core[n] = k
    tot_full, tot_core = sum(full.values()), sum(core.values())
    return {"phase1_full_lora_params_by_region": full, "phase1_full_lora_params": tot_full,
            "core_only_lora_params": tot_core, "recurrent_fraction_of_phase1_lora": tot_core / max(tot_full, 1)}  # fmt: skip


# ============================================================================================ evaluation helpers


def resolve_base(adapter, items, E, R, args, out_dir: Path, candidates: list[Path]):
    """Reuse a Phase 1 base-feature cache when item ids, labels and the step set match; else extract (pre-LoRA)."""
    ids, y = np.array([it.item_id for it in items]), np.array([it.label for it in items])
    for p in candidates:
        if p is None or not Path(p).exists():
            continue
        f = p1m.Feats.load(Path(p))
        steps = {int(m.group(1)) for n in f.names if (m := re.fullmatch(r"nll_r(\d+)_mean", n))}
        if np.array_equal(f.item_ids, ids) and np.array_equal(f.y, y) and steps == set(E):
            print(f"[base] reusing {p}", flush=True)
            return f, str(p)
        print(f"[base] cache {p} does not match (ids / labels / steps {sorted(steps)}); skipped", flush=True)
    path = out_dir / f"features_base_R{R}_n{len(items)}.npz"
    f = p1m.extract_features(adapter, items, E, R, args, "base features")
    f.save(path)
    return f, str(path)


def nll_utility(ft, base, E: list[int]) -> dict:
    if not np.array_equal(ft.item_ids, base.item_ids) or ft.names != base.names:
        raise ValueError("FT / base features not aligned")
    col = {n: i for i, n in enumerate(ft.names)}
    m, nm = ft.y == 1, ft.y == 0
    out: dict = {}
    for pre, feats in (("", ft), ("base_", base)):
        v = feats.X[:, col[f"nll_r{E[-1]}_mean"]].astype(np.float64)
        out[f"{pre}member_nll_rR_mean"] = float(v[m].mean())
        out[f"{pre}nonmember_nll_rR_mean"] = float(v[nm].mean())
        for r in E:
            w = feats.X[:, col[f"nll_r{r}_mean"]].astype(np.float64)
            out[f"{pre}nll_gap_r{r}"] = float(w[nm].mean() - w[m].mean())  # memorisation signal at depth r
        if "exp_exit_mean" in col:
            out[f"{pre}exp_exit_mean"] = float(feats.X[:, col["exp_exit_mean"]].mean())
    out["nonmember_nll_rR_increase_vs_base"] = out["nonmember_nll_rR_mean"] - out["base_nonmember_nll_rR_mean"]
    out["member_nll_rR_decrease_vs_base"] = out["base_member_nll_rR_mean"] - out["member_nll_rR_mean"]
    return out


@torch.no_grad()
def exit_kl_eval(adapter, peft_model, frozen_gate, items, args, R: int) -> dict:
    """Mean token KL(p_exit^FT || p_exit^base) and expected exit step on the evaluation set (LoRA + live gate vs
    LoRA disabled + frozen base gate); per item then averaged over all / members / held-out non-members."""
    tok = adapter.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = p1m.encode_texts(adapter, [it.prompt for it in items], args.max_len)
    order = np.argsort([-len(s) for s in seqs], kind="stable")
    kl_i, ex_ft, ex_b = (np.zeros(len(items)) for _ in range(3))
    steps = torch.arange(1, R + 1, dtype=torch.float32, device=adapter.device)
    core = adapter.model.model
    was_training = core.training
    core.eval()
    try:
        for s in range(0, len(order), args.batch_size):
            idx = order[s : s + args.batch_size]
            ids, am = right_pad([seqs[i] for i in idx], pad, adapter.device)
            _, _, g_ft = core(input_ids=ids, attention_mask=am, use_cache=False)
            lp_ft = exit_logpdf(g_ft)
            lp_b = base_exit_logpdf(adapter, peft_model, frozen_gate, ids, am, R)
            w = am.float()
            den = w.sum(1)
            kl_i[idx] = ((token_kl(lp_ft, lp_b) * w).sum(1) / den).cpu().numpy()
            ex_ft[idx] = (((lp_ft.exp() * steps).sum(-1) * w).sum(1) / den).cpu().numpy()
            ex_b[idx] = (((lp_b.exp() * steps).sum(-1) * w).sum(1) / den).cpu().numpy()
    finally:
        core.train(was_training)
    y = np.array([it.label for it in items])
    out = {}
    for tag, sel in (("", np.ones(len(y), dtype=bool)), ("_member", y == 1), ("_nonmember", y == 0)):
        out[f"exit_kl{tag}"] = float(kl_i[sel].mean())
        out[f"exp_exit_ft{tag}"] = float(ex_ft[sel].mean())
        out[f"exp_exit_base{tag}"] = float(ex_b[sel].mean())
    return out


def gate_delta_norm(adapter, snap: dict) -> float:
    lin = gate_linear(adapter.model.model.early_exit_gate)
    d = (lin.weight.detach().float() - snap["weight"]).norm() ** 2
    if lin.bias is not None:
        d = d + (lin.bias.detach().float() - snap["bias"]).norm() ** 2
    return float(d.sqrt())


def headline(rep: dict) -> dict:
    return {k: {"auroc": rep["metrics"][k]["auroc"]["point"], "tpr_at_0.1pct_fpr": rep["metrics"][k]["tpr_at_0.1pct_fpr"]["point"]}
            for k in HEADLINE if k in rep["metrics"]}  # fmt: skip


def phase1_reference(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    ref = json.loads(path.read_text())
    return {"path": str(path), "epochs": {ep: headline(rep) for ep, rep in ref.get("epochs", {}).items()}}


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--model", default=None, help="default: ouro-1.4b (kl_gate_reg) / parcae-1.3b (parcae_core_only)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--base-cache", default=None, help="Phase 1 base-feature npz (checked for item / step alignment)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", default=None, help="lens steps E (default Ouro 1,2,3,4; Parcae 1,2,4,8)")
    p.add_argument("--epochs", default=None, help="evaluated epochs (default kl_gate_reg 1; parcae_core_only 1,2)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument("--kl-step0-tol", type=float, default=1e-3, help="max exit KL before the first optimizer step")
    p.add_argument("--loss-mode", default="expected_exit", choices=("expected_exit", "uniform_all", "last_step", "native"))
    p.add_argument("--unfreeze-gate", type=int, default=1, choices=(0, 1))
    p.add_argument("--blind-control", action="store_true", help="also evaluate attacks on the base features")
    p.add_argument("--save-lora", action="store_true")
    # Phase 1 defaults (kept identical so runs are comparable with K1 / K2)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--qas-per-author", type=int, default=4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--train-bs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--huginn-train-steps", type=int, nargs=2, default=(4, 4))
    p.add_argument("--gate-loss", default="auto", choices=("auto", "none", "adaptive"))
    p.add_argument("--gate-entropy-beta", type=float, default=0.05)
    p.add_argument("--gate-k", type=float, default=50.0)
    p.add_argument("--gate-gamma", type=float, default=0.005)
    p.add_argument("--gate-loss-weight", type=float, default=1.0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--lr-c", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()
    kl = args.mode == "kl_gate_reg"
    args.model = args.model or ("ouro-1.4b" if kl else "parcae-1.3b")
    if kl and args.model not in OURO_MODELS:
        raise SystemExit(f"kl_gate_reg needs an Ouro model {OURO_MODELS}")
    if not kl:
        if args.model not in PARCAE_MODELS:
            raise SystemExit(f"parcae_core_only needs {PARCAE_MODELS}")
        args.loss_mode, args.unfreeze_gate, args.kl_weight = "native", 0, 0.0  # Phase 1 K1 Parcae recipe
    args.epochs = args.epochs or ("1" if kl else "1,2")
    return args


def main() -> None:
    args = parse_args()
    configure_cache_env()
    torch.manual_seed(args.seed)
    t0 = time.time()
    kl_mode = args.mode == "kl_gate_reg"
    adapter = load_looped_model(args.model, device=args.device, dtype=torch.bfloat16)
    expected_arch = "ouro" if kl_mode else "parcae"
    if adapter.arch != expected_arch:
        raise SystemExit(f"{args.mode} needs arch={expected_arch}, got {adapter.arch}")
    E = [int(s) for s in args.steps.split(",")] if args.steps else list(p1m.DEFAULT_STEPS[adapter.arch])
    R = max(E)
    epochs = sorted({int(e) for e in args.epochs.split(",")})
    tag = f"{args.loss_mode}_gate{args.unfreeze_gate}_kl{args.kl_weight:g}" if kl_mode else "core_only"
    out_dir = Path(args.out_dir) if args.out_dir else RUNS_DIR / "phase2_mia_defense" / f"{args.mode}_{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"results_{tag}.json"

    train_items, eval_items = p1m.build_data(args)  # TOFU author-disjoint split, seed 42 (Phase 1)
    n_eval = len(eval_items)
    print(f"[data] train {len(train_items)} | eval {n_eval} (members {sum(it.label for it in eval_items)})", flush=True)
    fname = f"features_base_R{R}_n{n_eval}.npz"
    if kl_mode:
        cands = [f"phase1_k2_{args.model}", f"phase1_mia_k2_{args.model}", f"phase1_mia_k2_loss_gate_{args.model}",
                 f"phase1_k1_{args.model}", f"phase1_mia_k1_calibration_{args.model}"]  # fmt: skip
    else:
        cands = [f"phase1_k1_{args.model}", f"phase1_mia_k1_calibration_{args.model}"]
    candidates = ([Path(args.base_cache)] if args.base_cache else []) + [RUNS_DIR / d / fname for d in cands]
    base, base_path = resolve_base(adapter, eval_items, E, R, args, out_dir, candidates)

    results: dict = {
        "config": {**vars(args), "E": E, "R": R, "epochs_eval": epochs, "tag": tag, "base_cache": base_path},
        "epochs": {}, "train_stats": {},
    }  # fmt: skip
    if args.blind_control:
        results["blind_control"] = p1m.evaluate(p1m.attack_scores(base, None, E, args), base.y, base.groups, args)

    STATE.clear()
    STATE.update(calls=0, kl_sum=0.0, task_sum=0.0, n=0, R=R)
    if kl_mode:
        core = adapter.model.model
        if int(core.total_ut_steps) != R:
            raise SystemExit(f"model total_ut_steps={core.total_ut_steps} != R={R} (training and features must agree)")
        lin = gate_linear(core.early_exit_gate)
        if tuple(lin.weight.shape) != (1, adapter.hidden_size):
            raise SystemExit(f"unexpected early_exit_gate weight shape {tuple(lin.weight.shape)}")
        snap = {"weight": lin.weight.detach().float().clone(), "bias": None if lin.bias is None else lin.bias.detach().float().clone()}
        # Unfrozen gate: the live gate becomes an updated _Fp32Gate -> base gates come from the frozen snapshot.
        # Frozen gate: PEFT freezes it and Phase 1 never wraps it, so the live module *is* the base gate.
        STATE["frozen_gate"] = FrozenGate(snap["weight"], snap["bias"]).to(adapter.device) if args.unfreeze_gate else None
        STATE["gate_snapshot"] = {k: (None if v is None else v.to(adapter.device)) for k, v in snap.items()}
        p1m.train_loss = kl_train_loss
        p1m.get_peft_model = capturing_get_peft_model
        results["reference_phase1_k2"] = phase1_reference(
            RUNS_DIR / f"phase1_k2_{args.model}" / f"results_{args.loss_mode}_gate{args.unfreeze_gate}.json")
    else:
        expected = sorted(n for n, _ in adapter.model.named_modules() if CORE_NAME_RE.fullmatch(n))
        if not expected:
            raise SystemExit("no transformer.core_block.*.attn.c_{q,k,v,proj} modules found in the Parcae model")
        STATE["expected_core"] = expected
        results["lora_budget"] = lora_budget(adapter.model, args.lora_r)
        p1m.LORA_TARGETS["parcae"] = CORE_TARGET_REGEX  # in-memory override for this process only
        p1m.get_parcae_peft_model = checked_parcae_peft_model
        p1m.train_loss = logging_train_loss
        results["reference_phase1_k1_full_lora"] = phase1_reference(RUNS_DIR / f"phase1_k1_{args.model}" / "results_native.json")

    def dump() -> None:
        out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=p1m._jsonable))

    def on_epoch(ep: int) -> None:
        stats = {"task_loss_mean": STATE["task_sum"] / max(STATE["n"], 1), "n_batches": STATE["n"]}
        if kl_mode:
            stats["exit_kl_train_mean"] = STATE["kl_sum"] / max(STATE["n"], 1)
            stats["kl_step0"] = STATE.get("kl_step0")
        STATE.update(kl_sum=0.0, task_sum=0.0, n=0)
        results["train_stats"][str(ep)] = stats
        if ep not in epochs:
            return
        ft = p1m.extract_features(adapter, eval_items, E, R, args, f"FT features ep{ep}")
        ft.save(out_dir / f"features_ft_{tag}_ep{ep}.npz")
        scores = p1m.attack_scores(ft, base, E, args)
        np.savez_compressed(out_dir / f"scores_{tag}_ep{ep}.npz", y=ft.y, groups=ft.groups, **scores)
        rep = p1m.evaluate(scores, ft.y, ft.groups, args)
        util = {**nll_utility(ft, base, E), **{f"train_{k}": v for k, v in stats.items()}}
        if kl_mode:
            pm = STATE.get("peft_model")
            if pm is None:
                raise RuntimeError("PEFT model was not captured")
            ekl = exit_kl_eval(adapter, pm, STATE["frozen_gate"], eval_items, args, R)
            util.update(ekl)
            util[f"mean_exit_kl_ep{ep}"] = ekl["exit_kl"]
            util[f"gate_delta_norm_ep{ep}"] = gate_delta_norm(adapter, STATE["gate_snapshot"])
            if not args.unfreeze_gate and util[f"gate_delta_norm_ep{ep}"] != 0.0:
                raise AssertionError("frozen gate changed during training")
        results["epochs"][str(ep)] = {"headline": headline(rep), "utility": util, "mia": rep}
        dump()
        lt = rep["metrics"]["looptrace_full"]
        print(f"[ep {ep}] {p1m._headline(rep)} | LT TPR@0.1% {lt['tpr_at_0.1pct_fpr']['point']:.3f} | "
              f"NLL_rR mem {util['member_nll_rR_mean']:.3f} non {util['nonmember_nll_rR_mean']:.3f} "
              f"(base non {util['base_nonmember_nll_rR_mean']:.3f})"
              + (f" | exit-KL {util['exit_kl']:.4f} gate-delta {util[f'gate_delta_norm_ep{ep}']:.4f}" if kl_mode else ""),
              flush=True)  # fmt: skip

    save_dir = out_dir / f"lora_{tag}" if args.save_lora else None
    results["finetune"] = p1m.train_lora(adapter, train_items, max(epochs), args.lr, args, on_epoch=on_epoch,
                                         save_dir=save_dir)  # fmt: skip
    if not kl_mode:
        results["trainable"] = STATE.get("trainable")
        if results["trainable"] is None:
            raise RuntimeError("core-only verification did not run")
    results["privacy_utility"] = {
        ep: {**{f"{k}_{m}": v[m] for k, v in r["headline"].items() if k in ("looptrace_full", "single_r1", "single_rR")
                for m in v},
             **{k: r["utility"].get(k) for k in ("member_nll_rR_mean", "nonmember_nll_rR_mean",
                                                 "base_nonmember_nll_rR_mean", "exit_kl", "exit_kl_nonmember",
                                                 f"gate_delta_norm_ep{ep}")}}
        for ep, r in results["epochs"].items()
    }  # fmt: skip
    results["elapsed_sec"] = round(time.time() - t0, 1)
    dump()
    print(f"Saved {out_file} ({results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
