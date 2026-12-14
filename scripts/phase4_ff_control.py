#!/usr/bin/env python3
"""Feed-forward (non-looped) transformer control for LoopTrace-MIA.

A dense HF causal LM (default HuggingFaceTB/SmolLM2-1.7B, 24 layers; or --hf-model allenai/OLMo-2-0425-1B, 16 layers)
is run through the *unchanged* Phase 1 pipeline (phase1_mia_k123.main, read-only) with a "pseudo-step" adapter:

  pseudo-step r = 1..K  <->  decoder layer L_r (default K evenly spaced layers, L_r = r * n_layers / K:
                             SmolLM2 K=4 -> 6,12,18,24; K=8 -> 3,6,...,24)
  step state            = raw residual stream after layer L_r (forward hook; pre-final-norm, like Huginn's state)
  lens                  = native unembedding: lm_head(final_norm(h))  (logit lens; at L_K = n_layers this IS the
                          native forward, checked on every batch against the model's own logits)
StepAccumulator (loop_privacy.models.base) turns the K states into exactly the Phase 1 TraceResult fields, so the
feature columns / npz schema are identical: single-step blocks at the lens steps E, reld / cos between consecutive
probed layers, dnll / dent / tot_* between lens steps, lat_exit_* (no exit gate, as Huginn / Parcae). E defaults to
1,2,3,4 for K=4 (Ouro schema) and 1,2,4,8 for K=8 (Parcae schema); R = K.

Training: LoRA r16 / alpha 32 / dropout 0.05 on q_proj, k_proj, v_proj, o_proj (attention only, the Ouro target set),
AdamW lr 2e-4 wd 0.01, clip 1.0, native HF causal-LM loss, same data / epochs / evaluation as Phase 1. --train-path ouro
(default) uses Phase 1's Ouro branch of train_lora (micro-batch 4 x accumulation 4; the adapter reports arch "ouro"
only inside train_lora, where that branch is exactly "plain HF causal LM + q/k/v/o LoRA"); --train-path b1 uses the
Huginn branch (micro-batch 1 x accumulation 16).

Output dir (default): <runs>/phase4_ff_{k1|k3_enron10k}_{alias}_L{K}_s{seed} (phase4_feature_ablation and
phase4_reeval.py classify them as K1 / K3). Base features are deterministic for a dense model, so any finished seed of
the same (dataset, model, layers, E) is symlinked and recorded as config.base_cache.

Usage:
  python scripts/phase4_ff_control.py --dataset k1 --seed 0 --save-lora
  python scripts/phase4_ff_control.py --dataset k1 --n-probe 8 --seed 0
  python scripts/phase4_ff_control.py --dataset enron --epochs 3,5 --seed 1 --save-lora
  python scripts/phase4_ff_control.py --dataset k1 --hf-model allenai/OLMo-2-0425-1B --seed 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_common as pc  # noqa: E402

import torch  # noqa: E402

from loop_privacy.models.base import RecordSpec, StepAccumulator, TraceResult  # noqa: E402

DATASETS = {"k1": "k1_calibration", "enron": "k3_enron10k"}
KNOWN_ALIASES = {"HuggingFaceTB/SmolLM2-1.7B": "smollm2-1.7b", "allenai/OLMo-2-0425-1B": "olmo2-1b"}
ATTN_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


class DenseAdapter:
    """Pseudo-step tracing of a dense HF causal LM at a fixed subset of decoder layers (hooks removed in finally)."""

    arch = "dense"

    def __init__(self, model, tokenizer, layers: Sequence[int], alias: str, hf_id: str, check_tol: float):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.alias, self.hf_id = alias, hf_id
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "norm"):
            raise SystemExit(f"{hf_id}: expected model.model.layers and model.model.norm (Llama / OLMo-2 layout)")
        self.blocks, self.final_norm = inner.layers, inner.norm
        self.lm_head = model.get_output_embeddings()
        self.n_layers = len(self.blocks)
        self.layers = [int(l) for l in layers]
        if self.layers != sorted(set(self.layers)) or self.layers[0] < 1 or self.layers[-1] > self.n_layers:
            raise SystemExit(f"layers {self.layers} must be increasing in 1..{self.n_layers}")
        self.default_steps = len(self.layers)
        self.hidden_size = int(model.config.hidden_size)
        self.check_tol = check_tol
        self.lens_check = {"n_batches": 0, "max_abs_logit_diff": 0.0}

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def lens(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(h))

    @torch.no_grad()
    def forward_with_trace(self, input_ids, attention_mask=None, num_steps: Optional[int] = None,
                           record: Optional[RecordSpec] = None, **_) -> TraceResult:  # fmt: skip
        R = len(self.layers)
        if num_steps is not None and int(num_steps) != R:
            raise ValueError(f"num_steps {num_steps} != number of probed layers {R}")
        record = record or RecordSpec()
        dev = self.device
        ids = input_ids.to(dev)
        am = attention_mask.to(dev) if attention_mask is not None else None
        cap: dict = {}
        handles = []
        try:
            for r, L in enumerate(self.layers, start=1):
                def hook(_m, _inp, out, r=r):
                    cap[r] = out[0] if isinstance(out, (tuple, list)) else out

                handles.append(self.blocks[L - 1].register_forward_hook(hook))
            out = self.model(input_ids=ids, attention_mask=am, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        if sorted(cap) != list(range(1, R + 1)):
            raise RuntimeError(f"hooks captured steps {sorted(cap)}")
        acc = StepAccumulator(record, ids, am, R)
        for r in range(1, R + 1):
            acc.add(r, cap[r], self.lens)
        res = TraceResult(final_logits=out.logits, num_steps=R)
        acc.fill(res)
        if self.layers[-1] == self.n_layers:  # logit lens at the last layer == native logits
            lg = res.step_logits.get(R)
            lg = self.lens(cap[R]) if lg is None else lg
            d = (lg.float() - out.logits.float()).abs()
            if am is not None:
                d = d[am.bool()]
            mx = float(d.max())
            self.lens_check["n_batches"] += 1
            self.lens_check["max_abs_logit_diff"] = max(self.lens_check["max_abs_logit_diff"], mx)
            if mx > self.check_tol:
                raise AssertionError(f"last-layer logit lens differs from native logits by {mx:.4g} > {self.check_tol}")
        del cap
        return res

    def generate_at_step(self, *a, **k):
        raise NotImplementedError("not needed for the MIA control")


def default_layers(n_layers: int, k: int) -> List[int]:
    if n_layers % k:
        raise SystemExit(f"{n_layers} layers are not divisible by --n-probe {k}; pass --layers explicitly")
    return [n_layers * r // k for r in range(1, k + 1)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    p.add_argument("--hf-model", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--alias", default=None, help="model alias in names / configs (default from --hf-model)")
    p.add_argument("--n-probe", type=int, default=4, choices=(4, 8), help="K probed layers (R = K)")
    p.add_argument("--layers", default=None, help="explicit 1-indexed layer list (overrides --n-probe)")
    p.add_argument("--lens-steps", default=None, help="lens pseudo-steps E (default K=4: 1,2,3,4; K=8: 1,2,4,8)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", default=None, help="evaluated epochs (default k1 1,2,3; enron 3,5)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--train-path", default="ouro", choices=("ouro", "b1"), help="micro-batch 4 x 4 (ouro) or 1 x 16")
    p.add_argument("--batch-size", type=int, default=None, help="feature-extraction batch (default k1 8, enron 16)")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--attn-impl", default="sdpa")
    p.add_argument("--lens-check-tol", type=float, default=0.5, help="max |lens_L - native logits| (bf16)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--save-lora", action="store_true")
    p.add_argument("--no-base-link", action="store_true")
    p.add_argument("--no-quick-e0", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = pc.runs_dir()
    mode_p1 = DATASETS[args.dataset]
    ds = "k1" if args.dataset == "k1" else "k3_enron10k"
    alias = args.alias or KNOWN_ALIASES.get(args.hf_model) or args.hf_model.split("/")[-1].lower()
    epochs = args.epochs or ("1,2,3" if ds == "k1" else "3,5")
    ep_list = sorted({int(e) for e in epochs.split(",")})
    bs = args.batch_size or (8 if ds == "k1" else 16)

    from transformers import AutoConfig  # noqa: PLC0415

    from loop_privacy.config import configure_cache_env  # noqa: PLC0415

    configure_cache_env()
    n_layers = int(AutoConfig.from_pretrained(args.hf_model).num_hidden_layers)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else default_layers(n_layers, args.n_probe)
    K = len(layers)
    E = [int(x) for x in args.lens_steps.split(",")] if args.lens_steps else ([1, 2, 3, 4] if K == 4 else [1, 2, 4, 8])
    if max(E) != K or E != sorted(set(E)) or E[0] < 1:
        raise SystemExit(f"lens steps {E} must be increasing and end at K = {K}")
    out_dir = Path(args.out_dir) if args.out_dir else runs / f"phase4_ff_{ds}_{alias}_L{K}_s{args.seed}"
    print(f"[ff] {args.hf_model} ({n_layers} layers) alias={alias} probed layers {layers} lens steps {E} -> {out_dir}",
          flush=True)  # fmt: skip

    m = pc.p1m()
    holder: dict = {}
    orig_load, orig_train = m.load_looped_model, m.train_lora

    def dense_loader(name, device="cuda:0", dtype=torch.bfloat16, **k):
        if name != alias:
            return orig_load(name, device=device, dtype=dtype, **k)
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(args.hf_model)
        model = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype=dtype, attn_implementation=args.attn_impl)
        model.to(device)
        model.config.use_cache = False
        ad = DenseAdapter(model, tok, layers, alias, args.hf_model, args.lens_check_tol)
        holder["adapter"] = ad
        return ad

    def dense_train_lora(adapter, *a, **k):
        if getattr(adapter, "arch", None) != "dense" or args.train_path != "ouro":
            return orig_train(adapter, *a, **k)
        adapter.arch = "ouro"  # Phase 1 Ouro branch == HF causal LM + q/k/v/o LoRA, bs 4 x accum 4, native loss
        try:
            return orig_train(adapter, *a, **k)
        finally:
            adapter.arch = "dense"

    m.MODELS = tuple(m.MODELS) + (alias,)
    m.DEFAULT_STEPS["dense"] = list(E)
    m.LORA_TARGETS["dense"] = list(ATTN_TARGETS)
    if list(m.LORA_TARGETS["ouro"]) != ATTN_TARGETS:
        raise AssertionError(f"Phase 1 Ouro LoRA targets {m.LORA_TARGETS['ouro']} != {ATTN_TARGETS}")
    m.load_looped_model = dense_loader
    m.train_lora = dense_train_lora

    base_link = None
    if not args.no_base_link:
        def same_dense(js) -> bool:
            ff = (js.get("phase4") or {}).get("ff") or {}
            return ff.get("hf_model") == args.hf_model and list(ff.get("layers", [])) == layers

        cands = [runs / f"phase4_ff_{ds}_{alias}_L{K}_s{s}" for s in range(10) if s != args.seed]
        match = {"max_len": args.max_len}
        if ds == "k1":
            match["qas_per_author"] = 4
        else:
            match.update(k3_members=1000, k3_nonmembers=10000)
        base_link = pc.find_sibling_base(cands, model=alias, mode=mode_p1, E=E, seed=None, match=match,
                                         extra_check=same_dense)  # deterministic dense model: seed-independent
        if base_link is not None:
            pc.link_base(out_dir, base_link)

    argv = ["--mode", mode_p1, "--model", alias, "--device", args.device, "--out-dir", out_dir, "--seed", args.seed,
            "--steps", pc.steps_str(E), "--epochs", ",".join(map(str, ep_list)), "--lr", repr(args.lr),
            "--lora-r", args.lora_r, "--batch-size", bs, "--max-len", args.max_len]  # fmt: skip
    if args.save_lora:
        argv.append("--save-lora")
    try:
        pc.run_phase1(argv)
    finally:
        m.load_looped_model, m.train_lora = orig_load, orig_train
    ad = holder.get("adapter")
    if ad is None:
        raise RuntimeError("dense adapter was not constructed")
    lens_check = dict(ad.lens_check)
    holder.clear()
    del ad
    torch.cuda.empty_cache()

    base_path = pc.resolved_base_of(out_dir, K)
    block: dict = {
        "script": "phase4_ff_control",
        "ff": {"hf_model": args.hf_model, "alias": alias, "n_layers": n_layers, "layers": layers, "lens_steps": E,
               "pseudo_step_to_layer": {r: layers[r - 1] for r in range(1, K + 1)},
               "state": "raw residual stream after the decoder layer (pre final norm)",
               "lens": "lm_head(final_norm(h)) (native unembedding)", "lora_targets": ATTN_TARGETS,
               "train_path": args.train_path, "lens_check": lens_check},
        "base_linked_from": str(base_link) if base_link else None,
    }  # fmt: skip
    if not args.no_quick_e0:
        block["quick_e0"] = pc.quick_e0(out_dir, "native", seed=args.seed, n_jobs=args.n_jobs, base_path=base_path)
    pc.augment_results(out_dir, "native", block, base_cache=base_link,
                       config_updates={"hf_model": args.hf_model, "probe_layers": layers})  # fmt: skip


if __name__ == "__main__":
    main()
