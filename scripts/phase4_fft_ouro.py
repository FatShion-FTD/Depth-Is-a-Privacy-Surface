#!/usr/bin/env python3
"""Phase 4 P1: full fine-tuning (FFT) control for LoopTrace-MIA on Ouro-1.4B (does the trajectory signal survive when
every weight -- embeddings, all recurrent blocks, the Ponder gate, the LM head -- is updated instead of a LoRA?).

The *unchanged* Phase 1 pipeline (phase1_mia_k123.main, read-only) runs in-process; only ``train_lora`` is swapped
for an FFT trainer with the same signature and ``args.loss_mode`` is relabelled "fft" after parsing (so the outputs are
results_fft.json / features_ft_fft_ep{e}.npz / scores_fft_ep{e}.npz -- same schema, same data split, same
pre-training base features, same per-epoch evaluation). Phase 0/1/2/3 files are not modified.

FFT recipe (memory budget < 14 GB on Ouro-1.4B, ~1.4B parameters):
  * model weights stay bf16 (forward / feature extraction numerics identical to the LoRA runs);
  * gradient checkpointing (Ouro decoder layers are GradientCheckpointingLayer; use_reentrant=False);
  * fp32 master copies of all weights; transformers.optimization.Adafactor(masters, lr, relative_step=False,
    scale_parameter=False, warmup_init=False, clip_threshold=1.0, weight_decay=0.01) -- factored second moments, no
    first moment (beta1=None), so the optimizer state is O(rows + cols) per matrix;
  * micro-batch 4 x accumulation 4 (Phase 1 Ouro recipe), the Phase 1 native loss (HF Ouro loss on the exit-PDF
    expected logits, padding masked to -100), Phase 1's per-epoch permutation (np.random.default_rng(seed));
  * per optimizer step: global grad-norm clip to 1.0 computed in fp32 over the bf16 grads, then the fp32 master grads
    are created chunk by chunk (<= --chunk-numel elements alive), Adafactor steps that chunk, the bf16 weights are
    re-cast from the masters and the grads freed;
  * peak ~ 2.9 (bf16 weights) + 2.9 (bf16 grads) + 5.7 (fp32 masters) + activations ~ 12.5-13 GB. The peak after the
    first optimizer step is checked against --vram-limit-gb (default 14; abort with a hint instead of risking OOM).
  Trainable parameter count is asserted > --min-trainable (1.3e9).

Base features: Ouro feature extraction is deterministic, so the same-seed LoRA sibling's features_base_R4_n*.npz is
symlinked (phase4_k1_ouro-1.4b_s{seed} / phase4_k3_enron10k_ouro-1.4b_s{seed}; seed 0 also phase1_k1_ouro-1.4b /
phase3_k3_enron10k_ouro-1.4b; else any finished seed) and recorded as config.base_cache.

Per epoch (phase4 block of results_fft.json): train loss, pre-clip grad norm, peak VRAM, parameter drift
||theta_ep - theta_0|| (total / embeddings+head / recurrent blocks / gate), member / non-member NLL at r=R
(phase2_mia_defense.nll_utility) and quick E0 point scores; the same-seed LoRA run's headline is attached for reference.

Output dir (default): <runs>/phase4_fft_{k1|k3_enron10k}_ouro-1.4b_lr{lr}_s{seed}  (K1 / K3 in phase4_reeval /
phase4_feature_ablation via the fft_k1 / fft_k3 patterns).

Usage:
  python scripts/phase4_fft_ouro.py --dataset k1 --seed 0 --device cuda:0
  python scripts/phase4_fft_ouro.py --dataset enron --epochs 1,2,3,4,5 --seed 0 --device cuda:1
  python scripts/phase4_fft_ouro.py --dataset k1 --train-bs 2 --grad-accum 8 --seed 1      # lower-memory micro-batching
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_common as pc  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

DATASETS = {"k1": "k1_calibration", "enron": "k3_enron10k"}
TAG = "fft"
MODEL = "ouro-1.4b"


class MasterAdafactor:
    """Adafactor on fp32 master copies of bf16 parameters, stepped in chunks of <= ``chunk_numel`` fp32 grads."""

    def __init__(self, params: List[torch.nn.Parameter], lr: float, weight_decay: float, chunk_numel: int):
        from transformers.optimization import Adafactor  # noqa: PLC0415

        self.params = params
        self.masters = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
        self.opt = Adafactor(self.masters, lr=lr, relative_step=False, scale_parameter=False, warmup_init=False,
                             clip_threshold=1.0, weight_decay=weight_decay)  # fmt: skip
        self.chunk_numel = int(chunk_numel)
        self.n_steps = 0

    @torch.no_grad()
    def grad_norm(self) -> float:
        sq = None
        for p in self.params:
            if p.grad is not None:
                v = torch.linalg.vector_norm(p.grad, dtype=torch.float32) ** 2
                sq = v if sq is None else sq + v
        return 0.0 if sq is None else float(sq.sqrt())

    @torch.no_grad()
    def step(self, clip_coef: float) -> None:
        idx: List[int] = []
        numel = 0
        for i, (p, mp) in enumerate(zip(self.params, self.masters)):
            if p.grad is None:
                continue
            g = p.grad.float()
            if clip_coef < 1.0:
                g.mul_(clip_coef)
            mp.grad = g
            p.grad = None
            idx.append(i)
            numel += mp.numel()
            if numel >= self.chunk_numel:
                self._flush(idx)
                idx, numel = [], 0
        if idx:
            self._flush(idx)
        self.n_steps += 1

    def _flush(self, idx: List[int]) -> None:
        self.opt.step()  # only masters with a grad (this chunk) are updated
        for i in idx:
            self.params[i].copy_(self.masters[i])
            self.masters[i].grad = None


def param_group(name: str) -> str:
    if "early_exit_gate" in name:
        return "gate"
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "embed_head"
    return "blocks"


def make_fft_trainer(cli, out_dir: Path, state: dict):
    m = pc.p1m()

    def fft_train(adapter, items, epochs: int, lr: float, args, on_epoch=None, save_dir=None) -> dict:  # noqa: ARG001
        if adapter.arch != "ouro":
            raise SystemExit("FFT control is implemented for Ouro only")
        model, tok, dev = adapter.model, adapter.tokenizer, adapter.device
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not getattr(model, "is_gradient_checkpointing", False):
            raise RuntimeError("gradient checkpointing could not be enabled (FFT would exceed the memory budget)")
        model.requires_grad_(True)
        named = list(model.named_parameters())  # tied weights appear once
        params = [p for _, p in named]
        n_train = int(sum(p.numel() for p in params))
        dtypes = sorted({str(p.dtype) for p in params})
        print(f"[fft] trainable parameters {n_train:,} ({len(params)} tensors, dtypes {dtypes})", flush=True)
        if n_train <= cli.min_trainable:
            raise AssertionError(f"trainable parameters {n_train:,} <= {cli.min_trainable:,.0f}")
        if dtypes != ["torch.bfloat16"]:
            raise AssertionError(f"expected bf16 weights, got {dtypes}")
        groups = [param_group(n) for n, _ in named]
        if "gate" not in groups:
            raise AssertionError("Ponder gate parameters not found among the trainable tensors")
        opt = MasterAdafactor(params, lr, cli.weight_decay, cli.chunk_numel)
        theta0 = [p.detach().to("cpu", copy=True) for p in params] if not cli.no_drift else None
        enc = [e for e in m.encode_texts(adapter, [it.prompt for it in items], args.max_len) if len(e) >= 4]
        bs, accum = args.train_bs, args.grad_accum
        rng = np.random.default_rng(args.seed)  # Phase 1 per-epoch permutation stream
        log: dict = {"method": "full fine-tuning", "epochs": epochs, "lr": lr, "loss_mode": "native (Phase 1 Ouro)",
                     "optimizer": {"name": "transformers.optimization.Adafactor on fp32 masters", "relative_step": False,
                                   "scale_parameter": False, "warmup_init": False, "clip_threshold": 1.0,
                                   "weight_decay": cli.weight_decay, "beta1": None, "chunk_numel": cli.chunk_numel},
                     "global_grad_clip": cli.clip, "micro_batch": bs, "grad_accum": accum, "n_train": len(enc),
                     "trainable_params": n_train, "trainable_tensors": len(params),
                     "trainable_params_by_group": {g: int(sum(p.numel() for p, gg in zip(params, groups) if gg == g))
                                                   for g in sorted(set(groups))},
                     "gradient_checkpointing": True, "epoch_losses": [], "per_epoch": {}}  # fmt: skip
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.time()
        for ep in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(enc))
            starts = list(range(0, len(order), bs))
            run, n, gns, n_clip = 0.0, 0, [], 0
            for i, s in enumerate(starts):
                seqs = [enc[j] for j in order[s : s + bs]]
                lens = [len(x) for x in seqs]
                ids = torch.full((len(seqs), max(lens)), pad, dtype=torch.long, device=dev)
                am = torch.zeros_like(ids)
                for b, x in enumerate(seqs):
                    ids[b, : lens[b]], am[b, : lens[b]] = torch.tensor(x, device=dev), 1
                loss = model(input_ids=ids, attention_mask=am, labels=ids.masked_fill(am == 0, -100), use_cache=False).loss
                (loss / accum).backward()
                run, n = run + float(loss.detach()), n + 1
                if (i + 1) % accum == 0 or i == len(starts) - 1:
                    gn = opt.grad_norm()
                    coef = min(1.0, cli.clip / (gn + 1e-6))
                    gns.append(gn)
                    n_clip += int(coef < 1.0)
                    opt.step(coef)
                    if opt.n_steps == 1:
                        peak = torch.cuda.max_memory_allocated(dev) / 2**30
                        log["peak_vram_gb_first_step"] = peak
                        print(f"[fft] peak VRAM after the first optimizer step: {peak:.2f} GB", flush=True)
                        if cli.vram_limit_gb and peak > cli.vram_limit_gb:
                            raise RuntimeError(f"peak VRAM {peak:.2f} GB > --vram-limit-gb {cli.vram_limit_gb}; rerun "
                                               "with --train-bs 2 --grad-accum 8 (same effective batch)")  # fmt: skip
                if n % 20 == 0:
                    print(f"[fft] ep {ep} micro-batch {n}/{len(starts)} loss {run / n:.4f}", flush=True)
            peak = torch.cuda.max_memory_allocated(dev) / 2**30
            ent = {"train_loss": run / max(n, 1), "n_optimizer_steps_total": opt.n_steps,
                   "grad_norm_preclip_mean": float(np.mean(gns)) if gns else None,
                   "grad_norm_preclip_max": float(np.max(gns)) if gns else None,
                   "frac_steps_clipped": n_clip / max(len(gns), 1), "peak_vram_gb_train": peak,
                   "elapsed_s": time.time() - t0}  # fmt: skip
            if theta0 is not None:
                sq = {"total": 0.0, "embed_head": 0.0, "blocks": 0.0, "gate": 0.0}
                with torch.no_grad():
                    for p, p0, g in zip(params, theta0, groups):
                        d = float((p.detach().float().cpu() - p0.float()).pow(2).sum())
                        sq["total"] += d
                        sq[g] += d
                ent["param_drift_l2"] = {k: v**0.5 for k, v in sq.items()}
            log["epoch_losses"].append(ent["train_loss"])
            print(f"[fft] epoch {ep}: loss {ent['train_loss']:.4f} | grad-norm {ent['grad_norm_preclip_mean']:.3f} "
                  f"(clipped {ent['frac_steps_clipped']:.0%}) | peak {peak:.2f} GB"
                  + (f" | drift {ent['param_drift_l2']['total']:.3f}" if theta0 is not None else ""), flush=True)  # fmt: skip
            model.eval()
            torch.cuda.reset_peak_memory_stats(dev)
            if on_epoch is not None:
                on_epoch(ep)
            ent["peak_vram_gb_eval"] = torch.cuda.max_memory_allocated(dev) / 2**30
            log["per_epoch"][str(ep)] = ent
            torch.cuda.reset_peak_memory_stats(dev)
        if cli.save_model:
            sd = out_dir / "fft_model"
            model.save_pretrained(sd, safe_serialization=True)
            tok.save_pretrained(sd)
            log["saved_model"] = str(sd)
        model.requires_grad_(False)
        del opt, theta0
        torch.cuda.empty_cache()
        state["log"] = log
        return log

    return fft_train


def lora_reference(run_dir: Path) -> Optional[dict]:
    jp = run_dir / "results_native.json"
    if not jp.exists():
        return None
    js = json.loads(jp.read_text())
    out = {"path": str(jp), "lr": (js.get("config") or {}).get("lr_resolved"), "epochs": {}}
    for ep, rep in (js.get("epochs") or {}).items():
        mt = rep.get("metrics", {})
        out["epochs"][ep] = {k: mt[k]["auroc"]["point"] for k in ("looptrace_full", "single_rR", "bb_loss", "bb_minkpp20")
                             if k in mt}  # fmt: skip
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    p.add_argument("--model", default=MODEL, choices=(MODEL,), help="Ouro-1.4B only (2.6B FFT exceeds the budget)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", default=None, help="evaluated epochs (default k1 1,2,3,4; enron 1,2,3,4,5)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip (Phase 1 value)")
    p.add_argument("--train-bs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--chunk-numel", type=int, default=64_000_000, help="max fp32 master grads alive per Adafactor call")
    p.add_argument("--min-trainable", type=float, default=1.3e9)
    p.add_argument("--vram-limit-gb", type=float, default=14.0, help="abort if exceeded after step 1 (0 = off)")
    p.add_argument("--batch-size", type=int, default=None, help="feature-extraction batch (default k1 8, enron 16)")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--save-model", action="store_true", help="save the final FFT weights (~2.9 GB) to <out>/fft_model")
    p.add_argument("--no-drift", action="store_true", help="skip the CPU theta_0 copy / drift norms")
    p.add_argument("--no-base-link", action="store_true")
    p.add_argument("--no-quick-e0", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    runs = pc.runs_dir()
    mode_p1 = DATASETS[cli.dataset]
    ds = "k1" if cli.dataset == "k1" else "k3_enron10k"
    ep_list = sorted({int(e) for e in (cli.epochs or ("1,2,3,4" if ds == "k1" else "1,2,3,4,5")).split(",")})
    bs = cli.batch_size or (8 if ds == "k1" else 16)
    out_dir = Path(cli.out_dir) if cli.out_dir else runs / f"phase4_fft_{ds}_{MODEL}_lr{cli.lr:g}_s{cli.seed}"
    m = pc.p1m()
    E = list(m.DEFAULT_STEPS["ouro"])

    # ------------------------------------------------------------------ base features of the same-seed LoRA sibling
    lora_dir = runs / (f"phase4_k1_{MODEL}_s{cli.seed}" if ds == "k1" else f"phase4_k3_enron10k_{MODEL}_s{cli.seed}")
    p13 = runs / (f"phase1_k1_{MODEL}" if ds == "k1" else f"phase3_k3_enron10k_{MODEL}")
    match = {"max_len": cli.max_len}
    match.update({"qas_per_author": 4} if ds == "k1" else {"k3_members": 1000, "k3_nonmembers": 10000})
    base_link, base_how = None, None
    if not cli.no_base_link:
        same = [lora_dir] + ([p13] if cli.seed == 0 else [])
        base_link = pc.find_sibling_base(same, model=MODEL, mode=mode_p1, E=E, seed=cli.seed, match=match)
        base_how = "same-seed LoRA sibling" if base_link else None
        if base_link is None:  # Ouro extraction is seed-independent
            anyseed = [p13] + [runs / (lora_dir.name.rsplit("_s", 1)[0] + f"_s{s}") for s in range(10)]
            base_link = pc.find_sibling_base(anyseed, model=MODEL, mode=mode_p1, E=E, seed=None, match=match)
            base_how = "other-seed sibling (Ouro base features are seed-independent)" if base_link else None
        if base_link is not None:
            pc.link_base(out_dir, base_link)
    print(f"[fft] {ds} lr {cli.lr:g} epochs {ep_list} -> {out_dir} | base: {base_link} ({base_how})", flush=True)

    # ------------------------------------------------------------------ in-memory patches (this process only)
    state: dict = {}
    orig_train, orig_parse = m.train_lora, m.parse_args

    def parse_fft():
        a = orig_parse()
        a.loss_mode = TAG  # tag -> results_fft.json / features_ft_fft_ep*.npz; the FFT trainer ignores loss_mode
        return a

    m.train_lora = make_fft_trainer(cli, out_dir, state)
    m.parse_args = parse_fft
    argv = ["--mode", mode_p1, "--model", MODEL, "--device", cli.device, "--out-dir", out_dir, "--seed", cli.seed,
            "--steps", pc.steps_str(E), "--epochs", ",".join(map(str, ep_list)), "--lr", repr(cli.lr),
            "--batch-size", bs, "--max-len", cli.max_len, "--train-bs", cli.train_bs, "--grad-accum", cli.grad_accum]  # fmt: skip
    try:
        pc.run_phase1(argv)
    finally:
        m.train_lora, m.parse_args = orig_train, orig_parse
    if "log" not in state:
        raise RuntimeError("FFT trainer did not run")
    torch.cuda.empty_cache()

    base_path = pc.resolved_base_of(out_dir, max(E))
    block: dict = {
        "script": "phase4_fft_ouro", "dataset": cli.dataset, "finetune": "full fine-tuning (all weights incl. gate)",
        "base_linked_from": str(base_link) if base_link else None, "base_link_rule": base_how,
        "per_epoch_train": state["log"]["per_epoch"], "trainable_params": state["log"]["trainable_params"],
        "utility_by_epoch": pc.nll_by_epoch(out_dir, TAG, base_path) if base_path else None,
        "lora_reference_same_seed": lora_reference(lora_dir) or (lora_reference(p13) if cli.seed == 0 else None),
    }  # fmt: skip
    if not cli.no_quick_e0:
        block["quick_e0"] = pc.quick_e0(out_dir, TAG, seed=cli.seed, n_jobs=cli.n_jobs, base_path=base_path)
    pc.augment_results(out_dir, TAG, block, base_cache=base_link,
                       config_updates={"dataset": cli.dataset, "finetune_method": "fft"})  # fmt: skip


if __name__ == "__main__":
    main()
