#!/usr/bin/env python3
"""Tuned-Lens readout for the feed-forward (non-looped) LoopTrace control.

Question: is the FF control's (SmolLM2-1.7B / OLMo-2-1B) LoopTrace verdict an artefact of the *raw* logit lens being a
poor readout at intermediate layers? Phase 4 (phase4_ff_control) reads each probed layer L_r with
lm_head(final_norm(h_L)). Here every probed layer except the last gets a Tuned Lens translator (Belrose et al. 2023)

    h -> h + W_L h + b_L      (W_L, b_L zero-initialised = raw logit lens at step 0; fp32)

followed by the model's own frozen final norm + unembedding; the last layer (L = n_layers) stays the identity, so the
native-logit check of phase4_ff_control still applies. Translators are fitted on the PRE-FT base model only, by
KL(final-layer distribution || lens distribution), on public WikiText-103 (Salesforce/wikitext, raw v1; train shard 0 for
fitting, validation split for held-out KL / perplexity). No TOFU / Enron text is ever used for the lens, and the same
translators read both the pre-FT base and the LoRA fine-tuned model (so the blind DiD stays a like-for-like contrast).

Stages (each resumable / skip-if-done):
  lens      <out>/<alias>/lens.pt + lens_eval.json   translators for the union of the K=4 and K=8 probed layers; held-out
                                                     per-layer KL and readout perplexity, raw vs tuned
  features  <out>/<ds>_<alias>_k<K>_s<seed>/         the UNCHANGED Phase 1 pipeline (phase1_mia_k123.main via
                                                     phase4_common.run_phase1; phase4_ff_control's DenseAdapter with the
                                                     per-layer tuned lens) -> features_base_R*, features_ft_native_ep*,
                                                     results_native.json (identical schema). Every extraction is done
                                                     twice from the same weights: tuned (features_*) and raw
                                                     (rawlens_features_*), so raw vs tuned is a paired comparison.
            FT weights: --ft-source auto = the Phase 4 saved LoRA (phase4_ff_*/lora_native = the FINAL epoch only:
            TOFU ep3, Enron ep5) when it covers every requested epoch, else a same-recipe retrain (Phase 4 argv: lr,
            LoRA r16, bs 4x4, max_len, data split, seed). Default epochs: TOFU 3 (saved adapter), Enron 3,5 (retrain;
            the epoch-3 adapter was never saved).
  e0        <run>/e0_{tuned,raw}_ep*.json + summary   phase3_reeval_mia_cv.evaluate_feats (SGKF x 10, cluster
                                                     bootstrap 2000, blind DiD) for tuned and raw features, plus the
                                                     Phase 4 E0 cache entry of the original run; verdict =
                                                     make_acl_tables.verdict (CI(Delta_best) > 0, DiD p < .05, CI(DiD) > 0)

Output: <runs>/phase5_tuned_lens_ff/summary.json   (smoke runs go to <runs>/phase5_tuned_lens_ff/smoke/)

Usage:
  python scripts/phase5_tuned_lens_ff.py --list
  python scripts/phase5_tuned_lens_ff.py --smoke --models smollm2-1.7b --domains k1 --device cuda:0
  python scripts/phase5_tuned_lens_ff.py --device cuda:0                     # lens + features + e0, seed 0
  python scripts/phase5_tuned_lens_ff.py --seeds 0,1,2 --stage features      # SmolLM2 seeds 1-2 (OLMo-2: seed 0 only in P4)
  python scripts/phase5_tuned_lens_ff.py --stage e0 --n-jobs 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_common as pc  # noqa: E402  (read-only)

VERSION = "p5-tl-v1"
HF = {"smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B", "olmo2-1b": "allenai/OLMo-2-0425-1B"}
DS = {"k1": ("k1_calibration", "k1", "K1"), "enron": ("k3_enron10k", "k3_enron10k", "K3")}  # mode, dir tag, E0 family
FF_DEFAULTS = {"lr": 2e-4, "lora_r": 16, "max_len": 256, "batch_size": {"k1": 8, "enron": 16}}  # phase4_ff_control
COMP_BEST, COMP_PD = "looptrace_full__vs__best_single_any", "looptrace_full__vs__permuted_dim"
WIKI = {"train": "wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "validation": "wikitext-103-raw-v1/validation-00000-of-00001.parquet"}  # fmt: skip


def root(args) -> Path:
    r = pc.runs_dir() / "phase5_tuned_lens_ff"
    return r / "smoke" if args.smoke else r


def dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(path)


def sha1_file(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def n_layers_of(alias: str) -> int:
    from transformers import AutoConfig  # noqa: PLC0415

    return int(AutoConfig.from_pretrained(HF[alias]).num_hidden_layers)


def probe_layers(n_layers: int, K: int) -> List[int]:
    return [n_layers * r // K for r in range(1, K + 1)]  # == phase4_ff_control.default_layers


def lens_layers(n_layers: int) -> List[int]:
    """translators for the union of the K=4 / K=8 readout layers (the last layer is the identity)."""
    return sorted((set(probe_layers(n_layers, 4)) | set(probe_layers(n_layers, 8))) - {n_layers})


def p4_dir(alias: str, ds: str, K: int, seed: int) -> Path:
    return pc.runs_dir() / f"phase4_ff_{DS[ds][1]}_{alias}_k{K}_s{seed}"


def p4_config(alias: str, ds: str, K: int, seed: int) -> dict:
    jp = p4_dir(alias, ds, K, seed) / "results_native.json"
    if not jp.exists():
        return {}
    try:
        return json.loads(jp.read_text()).get("config", {}) or {}
    except json.JSONDecodeError:
        return {}


def run_name(alias: str, ds: str, K: int, seed: int) -> str:
    return f"{DS[ds][1]}_{alias}_k{K}_s{seed}"


def requested_epochs(args, ds: str) -> List[int]:
    s = args.epochs_k1 if ds == "k1" else args.epochs_enron
    return sorted({int(e) for e in s.split(",")})


def plan_source(args, alias: str, ds: str, K: int, seed: int) -> dict:
    cfg = p4_config(alias, ds, K, seed)
    lora = p4_dir(alias, ds, K, seed) / "lora_native"
    saved_ep = max(cfg["epochs_eval"]) if cfg.get("epochs_eval") and cfg.get("save_lora") else None
    has = (lora / "adapter_model.safetensors").exists() and saved_ep is not None
    eps = requested_epochs(args, ds)
    src = args.ft_source
    if src == "auto":
        src = "saved" if (has and set(eps) <= {saved_ep}) else "retrain"
    if src == "saved" and not (has and set(eps) <= {saved_ep}):
        raise SystemExit(f"{alias}/{ds}/s{seed}: --ft-source saved but the saved LoRA covers epoch {saved_ep} only "
                         f"(requested {eps}; adapter present: {has})")
    return {"source": src, "epochs": eps, "p4_dir": str(p4_dir(alias, ds, K, seed)), "p4_config_found": bool(cfg),
            "lora_dir": str(lora) if has else None, "saved_epoch": saved_ep}  # fmt: skip


# ============================================================================================ tuned lens


def _torch():
    import torch  # noqa: PLC0415

    return torch


def make_lens(d: int, layers: List[int]):
    torch = _torch()

    class TunedLens(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = list(layers)
            self.tr = torch.nn.ModuleDict({str(L): torch.nn.Linear(d, d, bias=True) for L in layers})
            for m in self.tr.values():
                torch.nn.init.zeros_(m.weight)
                torch.nn.init.zeros_(m.bias)

        def translate(self, h, L: int):
            if str(L) not in self.tr:
                return h
            x = h.float()
            return (x + self.tr[str(L)](x)).to(h.dtype)

    return TunedLens()


def load_lens(path: Path, device):
    torch = _torch()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    lens = make_lens(int(ck["hidden_size"]), [int(L) for L in ck["layers"]])
    lens.load_state_dict(ck["state_dict"])
    return lens.to(device).eval().requires_grad_(False), ck


def load_dense(alias: str, device, attn: str = "sdpa"):
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(HF[alias])
    model = AutoModelForCausalLM.from_pretrained(HF[alias], torch_dtype=torch.bfloat16, attn_implementation=attn)
    model.to(device).eval().requires_grad_(False)
    model.config.use_cache = False
    return tok, model


def wiki_blocks(tok, split: str, n_blocks: int, seq_len: int, seed: int) -> "np.ndarray":
    """[n_blocks, seq_len] token blocks of packed WikiText-103 (public; never member data); BOS as the tokenizer adds."""
    import pandas as pd  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = hf_hub_download("Salesforce/wikitext", WIKI[split], repo_type="dataset")
    texts = [t for t in pd.read_parquet(path)["text"].tolist() if t.strip()]
    probe = tok.encode("a", add_special_tokens=True)
    bos = probe[: len(probe) - len(tok.encode("a", add_special_tokens=False))]
    body = seq_len - len(bos)
    need = n_blocks * body
    ids: List[int] = []
    for i in range(0, len(texts), 2000):
        for e in tok(texts[i : i + 2000], add_special_tokens=False)["input_ids"]:
            ids.extend(e)
        if len(ids) >= need * (3 if split == "train" else 1):  # train: 3x pool, then a seeded subsample of blocks
            break
    nb = len(ids) // body
    if nb < n_blocks:
        raise SystemExit(f"WikiText {split}: only {nb} blocks of {body} tokens (< {n_blocks})")
    arr = np.array(ids[: nb * body], dtype=np.int64).reshape(nb, body)
    pick = np.sort(np.random.default_rng(seed).choice(nb, n_blocks, replace=False)) if split == "train" else np.arange(n_blocks)
    arr = arr[pick]
    if bos:
        arr = np.concatenate([np.tile(np.array(bos, dtype=np.int64), (n_blocks, 1)), arr], axis=1)
    return arr


class Capture:
    """forward hooks on decoder blocks -> raw residual after block L (pre final norm; == phase4_ff_control)."""

    def __init__(self, blocks, layers):
        self.cap, self.h = {}, []
        for L in layers:
            def hook(_m, _i, out, L=L):
                self.cap[L] = out[0] if isinstance(out, (tuple, list)) else out

            self.h.append(blocks[L - 1].register_forward_hook(hook))

    def remove(self):
        for h in self.h:
            h.remove()


def lens_eval(model, lens, val: np.ndarray, layers: List[int], n_layers: int, bs: int, device) -> dict:
    """held-out per-layer KL(final || lens) and next-token NLL / perplexity, raw logit lens vs tuned lens."""
    torch = _torch()
    F = torch.nn.functional
    inner = model.model
    acc = {L: {"kl_raw": 0.0, "kl_tuned": 0.0, "nll_raw": 0.0, "nll_tuned": 0.0} for L in layers}
    nll_final, ntok = 0.0, 0
    cap = Capture(inner.layers, layers)
    try:
        with torch.no_grad():
            for s in range(0, len(val), bs):
                ids = torch.tensor(val[s : s + bs], device=device)
                lp_t = F.log_softmax(model(input_ids=ids, use_cache=False).logits.float(), -1)
                tgt = ids[:, 1:]
                n = tgt.numel()
                nll_final += float(-lp_t[:, :-1].gather(-1, tgt.unsqueeze(-1)).sum())
                ntok += n
                p_t = lp_t.exp()
                for L in layers:
                    for kind, h in (("raw", cap.cap[L]), ("tuned", lens.translate(cap.cap[L], L))):
                        lp = F.log_softmax(model.get_output_embeddings()(inner.norm(h)).float(), -1)
                        acc[L][f"kl_{kind}"] += float((p_t * (lp_t - lp)).sum(-1)[:, :-1].sum())
                        acc[L][f"nll_{kind}"] += float(-lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).sum())
                        del lp
                del lp_t, p_t
    finally:
        cap.remove()
    out = {"n_tokens": ntok, "final_ppl": math.exp(nll_final / ntok), "layers": {}}
    for L in layers:
        a = {k: v / ntok for k, v in acc[L].items()}
        out["layers"][str(L)] = {"kl_raw": a["kl_raw"], "kl_tuned": a["kl_tuned"], "ppl_raw": math.exp(min(a["nll_raw"], 50)),
                                 "ppl_tuned": math.exp(min(a["nll_tuned"], 50)), "nll_raw": a["nll_raw"],
                                 "nll_tuned": a["nll_tuned"], "depth_frac": L / n_layers}  # fmt: skip
    return out


def stage_lens(args, alias: str) -> Path:
    out = root(args) / alias
    path = out / "lens.pt"
    if path.exists() and not args.force_lens:
        print(f"[lens] {alias}: exists ({path})", flush=True)
        return path
    torch = _torch()
    F = torch.nn.functional
    dev = torch.device(args.device)
    torch.manual_seed(args.lens_seed)
    t0 = time.time()
    tok, model = load_dense(alias, dev)
    inner = model.model
    nL, d = len(inner.layers), int(model.config.hidden_size)
    layers = lens_layers(nL)
    steps, bs, L_seq = args.lens_train_steps, args.lens_bs, args.lens_seq_len
    train = wiki_blocks(tok, "train", steps * bs, L_seq, args.lens_seed)
    val = wiki_blocks(tok, "validation", args.lens_val_blocks, L_seq, 0)
    print(f"[lens] {alias}: {nL} layers, d={d}, translators at {layers}; WikiText train {train.shape} val {val.shape}",
          flush=True)  # fmt: skip
    lens = make_lens(d, layers).to(dev)
    before = lens_eval(model, lens, val, layers, nL, bs, dev)
    opt = torch.optim.AdamW(lens.parameters(), lr=args.lens_lr, weight_decay=0.0)
    warm = max(1, min(100, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    lm_head, norm = model.get_output_embeddings(), inner.norm
    cap = Capture(inner.layers, layers)
    curve = []
    try:
        for step in range(steps):
            ids = torch.tensor(train[step * bs : (step + 1) * bs], device=dev)
            with torch.no_grad():
                lp_t = F.log_softmax(model(input_ids=ids, use_cache=False).logits.float(), -1)
                p_t = lp_t.exp()
            losses = {}
            for L in layers:  # translators are independent -> per-layer backward is exact and frees each graph
                lp = F.log_softmax(lm_head(norm(lens.translate(cap.cap[L].detach(), L))).float(), -1)
                kl = (p_t * (lp_t - lp)).sum(-1).mean()
                kl.backward()
                losses[L] = float(kl)
                del lp, kl
            torch.nn.utils.clip_grad_norm_(lens.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            del lp_t, p_t
            if step % 50 == 0 or step == steps - 1:
                curve.append({"step": step, "kl": {str(L): v for L, v in losses.items()}})
                print(f"[lens] {alias} step {step}/{steps} KL " + " ".join(f"L{L}:{v:.3f}" for L, v in losses.items()),
                      flush=True)  # fmt: skip
    finally:
        cap.remove()
    lens.eval()
    after = lens_eval(model, lens, val, layers, nL, bs, dev)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"hf_model": HF[alias], "alias": alias, "n_layers": nL, "hidden_size": d, "layers": layers,
            "identity_layer": nL, "corpus": f"Salesforce/wikitext {WIKI['train']} (fit) / {WIKI['validation']} (eval)",
            "train_steps": steps, "batch": bs, "seq_len": L_seq, "tokens_seen": steps * bs * L_seq, "lr": args.lens_lr,
            "optimizer": "AdamW wd0, linear warmup + cosine, clip 1.0", "seed": args.lens_seed,
            "objective": "KL(final-layer softmax || softmax(lm_head(final_norm(h + W h + b))))", "version": VERSION}  # fmt: skip
    tmp = path.with_suffix(".pt.tmp")
    torch.save({**meta, "state_dict": {k: v.cpu() for k, v in lens.state_dict().items()}}, tmp)
    tmp.replace(path)
    ev = {"meta": meta, "eval_init_equals_raw": before, "eval_tuned": after, "train_curve": curve,
          "runtime_s": round(time.time() - t0, 1)}  # fmt: skip
    dump(ev, out / "lens_eval.json")
    for L in layers:
        a, b = after["layers"][str(L)], before["layers"][str(L)]
        print(f"[lens] {alias} L{L}: KL raw {b['kl_raw']:.3f} -> tuned {a['kl_tuned']:.3f} | ppl raw {a['ppl_raw']:.1f} "
              f"tuned {a['ppl_tuned']:.1f} (final {after['final_ppl']:.1f})", flush=True)  # fmt: skip
    del model, lens, opt
    torch.cuda.empty_cache()
    return path


# ============================================================================================ features (Phase 1 pipeline)


def tuned_adapter_cls():
    import phase4_ff_control as ffc  # noqa: PLC0415  (read-only)
    from loop_privacy.models.base import RecordSpec, StepAccumulator, TraceResult  # noqa: PLC0415

    torch = _torch()

    class TunedDenseAdapter(ffc.DenseAdapter):
        """phase4_ff_control.DenseAdapter whose readout at probed layer L is lm_head(final_norm(T_L(h))); states (reld,
        cos, hnorm) are the raw residuals as before. use_tuned=False restores the raw logit lens exactly."""

        def __init__(self, *a, tuned_lens=None, **k):
            super().__init__(*a, **k)
            self.tlens, self.use_tuned = tuned_lens, True
            miss = [L for L in self.layers if L != self.n_layers and str(L) not in tuned_lens.tr]
            if miss:
                raise SystemExit(f"no tuned-lens translator for probed layers {miss}")

        def lens_at(self, L: int):
            if not self.use_tuned or L == self.n_layers:
                return self.lens
            return lambda h: self.lens(self.tlens.translate(h, L))

        @torch.no_grad()
        def forward_with_trace(self, input_ids, attention_mask=None, num_steps=None, record=None, **_):
            # == DenseAdapter.forward_with_trace except the per-layer lens function
            R = len(self.layers)
            if num_steps is not None and int(num_steps) != R:
                raise ValueError(f"num_steps {num_steps} != number of probed layers {R}")
            record = record or RecordSpec()
            dev = self.device
            ids = input_ids.to(dev)
            am = attention_mask.to(dev) if attention_mask is not None else None
            cap = Capture(self.blocks, self.layers)
            try:
                out = self.model(input_ids=ids, attention_mask=am, use_cache=False)
            finally:
                cap.remove()
            acc = StepAccumulator(record, ids, am, R)
            for r, L in enumerate(self.layers, start=1):
                acc.add(r, cap.cap[L], self.lens_at(L))
            res = TraceResult(final_logits=out.logits, num_steps=R)
            acc.fill(res)
            if self.layers[-1] == self.n_layers:
                lg = res.step_logits.get(R)
                lg = self.lens(cap.cap[self.n_layers]) if lg is None else lg
                dd = (lg.float() - out.logits.float()).abs()
                if am is not None:
                    dd = dd[am.bool()]
                mx = float(dd.max())
                self.lens_check["n_batches"] += 1
                self.lens_check["max_abs_logit_diff"] = max(self.lens_check["max_abs_logit_diff"], mx)
                if mx > self.check_tol:
                    raise AssertionError(f"last-layer lens differs from native logits by {mx:.4g}")
            return res

    return TunedDenseAdapter


def link_sibling_bases(args, out_dir: Path, alias: str, ds: str, K: int, seed: int, lens_sha: str) -> List[str]:
    """tuned + raw base features are deterministic for (model, data, layers, lens): reuse another seed's files."""
    linked = []
    for s in range(10):
        if s == seed:
            continue
        sib = root(args) / run_name(alias, ds, K, s)
        jp = sib / "results_native.json"
        if not jp.exists():
            continue
        try:
            blk = json.loads(jp.read_text()).get("phase5") or {}
        except json.JSONDecodeError:
            continue
        if blk.get("lens_sha1") != lens_sha or not blk.get("complete"):
            continue
        for f in list(sib.glob("features_base_R*_n*.npz")) + list(sib.glob("rawlens_features_base_R*_n*.npz")):
            dst = out_dir / f.name
            if not dst.exists() and not dst.is_symlink():
                out_dir.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(f.resolve())
                linked.append(str(f.resolve()))
        if linked:
            break
    return linked


def stage_features(args, alias: str, ds: str, K: int, seed: int) -> Optional[Path]:
    torch = _torch()
    lens_path = root(args) / alias / "lens.pt"
    if not lens_path.exists():
        raise SystemExit(f"{lens_path} missing: run --stage lens first")
    plan = plan_source(args, alias, ds, K, seed)
    eps = plan["epochs"]
    out_dir = root(args) / run_name(alias, ds, K, seed)
    rj = out_dir / "results_native.json"
    if rj.exists():
        try:
            blk = json.loads(rj.read_text()).get("phase5") or {}
        except json.JSONDecodeError:
            blk = {}
        if blk.get("complete") and blk.get("epochs") == eps and all(
                (out_dir / f"features_ft_native_ep{e}.npz").exists() for e in eps):
            print(f"[features] {out_dir.name}: done (skip)", flush=True)
            return out_dir
    cfg = p4_config(alias, ds, K, seed) or p4_config(alias, ds, K, 0)
    lens_sha = sha1_file(lens_path)
    linked = link_sibling_bases(args, out_dir, alias, ds, K, seed, lens_sha)
    nL = n_layers_of(alias)
    layers = list(cfg.get("probe_layers") or probe_layers(nL, K))
    E = list(cfg.get("E") or ([1, 2, 3, 4] if K == 4 else [1, 2, 4, 8]))
    if layers != probe_layers(nL, K):
        raise SystemExit(f"Phase 4 probe layers {layers} != default {probe_layers(nL, K)}")
    print(f"[features] {out_dir.name}: source={plan['source']} epochs={eps} layers={layers} E={E}", flush=True)

    m = pc.p1m()
    import phase4_ff_control as ffc  # noqa: PLC0415

    TDA = tuned_adapter_cls()
    holder: dict = {}
    saved = {k: getattr(m, k) for k in ("MODELS", "load_looped_model", "train_lora", "extract_features", "build_data")}
    saved_steps, saved_tgt = dict(m.DEFAULT_STEPS), dict(m.LORA_TARGETS)
    orig_load, orig_train, orig_extract, orig_build = (saved[k] for k in ("load_looped_model", "train_lora",
                                                                          "extract_features", "build_data"))
    raw_written: List[str] = []

    def loader(name, device="cuda:0", dtype=torch.bfloat16, **k):
        if name != alias:
            return orig_load(name, device=device, dtype=dtype, **k)
        tok, model = load_dense(alias, device)
        lens, _ = load_lens(lens_path, device)
        model.requires_grad_(True)  # LoRA injection decides trainability (as phase4_ff_control: plain load)
        ad = TDA(model, tok, layers, alias, HF[alias], args.lens_check_tol, tuned_lens=lens)
        holder["adapter"] = ad
        return ad

    def train_retrain(adapter, *a, **k):  # == phase4_ff_control.dense_train_lora (train path "ouro")
        adapter.arch = "ouro"
        try:
            return orig_train(adapter, *a, **k)
        finally:
            adapter.arch = "dense"

    def train_saved(adapter, items, epochs, lr, a, on_epoch=None, save_dir=None):
        from peft import PeftModel  # noqa: PLC0415

        PeftModel.from_pretrained(adapter.model, plan["lora_dir"], is_trainable=False)  # injects in place
        adapter.model.eval()
        n_lora = sum(1 for n, _ in adapter.model.named_modules() if n.endswith("lora_A"))
        if n_lora == 0:
            raise RuntimeError("saved LoRA adapter was not injected")
        print(f"[features] loaded saved LoRA {plan['lora_dir']} ({n_lora} LoRA modules) = epoch {epochs}", flush=True)
        if on_epoch is not None:
            on_epoch(int(epochs))
        return {"source": "saved_phase4_lora", "lora_dir": plan["lora_dir"], "epoch": int(epochs), "n_lora_modules": n_lora}

    def extract_dual(adapter, items, E_, R_, a, desc):
        feats = orig_extract(adapter, items, E_, R_, a, desc)
        if args.no_raw or not hasattr(adapter, "use_tuned"):
            return feats
        mt = re.search(r"ep(\d+)", desc)
        name = (f"rawlens_features_base_R{R_}_n{len(items)}.npz" if desc == "base features"
                else f"rawlens_features_ft_native_ep{mt.group(1)}.npz" if mt else None)  # fmt: skip
        if name is None or (out_dir / name).exists():
            return feats
        adapter.use_tuned = False
        try:
            raw = orig_extract(adapter, items, E_, R_, a, desc + " [raw lens]")
        finally:
            adapter.use_tuned = True
        raw.save(out_dir / name)
        raw_written.append(name)
        return feats

    def build_smoke(a):
        tr, ev = orig_build(a)
        keep = set()
        for lab in (0, 1):
            gs = sorted({it.entity_id or it.item_id for it in ev if it.label == lab})[: args.smoke_groups]
            keep |= set(gs)
        ev = [it for it in ev if (it.entity_id or it.item_id) in keep]
        per: Dict[str, int] = {}
        ev2 = []
        for it in ev:
            g = it.entity_id or it.item_id
            if per.get(g, 0) < 4:
                ev2.append(it)
                per[g] = per.get(g, 0) + 1
        return tr[: args.smoke_train], ev2

    bs = int(cfg.get("batch_size") or FF_DEFAULTS["batch_size"][ds])
    argv = ["--mode", DS[ds][0], "--model", alias, "--device", args.device, "--out-dir", out_dir, "--seed", seed,
            "--steps", pc.steps_str(E), "--epochs", ",".join(map(str, eps)),
            "--lr", repr(float(cfg.get("lr_resolved") or cfg.get("lr") or FF_DEFAULTS["lr"])),
            "--lora-r", int(cfg.get("lora_r") or FF_DEFAULTS["lora_r"]), "--batch-size", bs,
            "--max-len", int(cfg.get("max_len") or FF_DEFAULTS["max_len"])]  # fmt: skip
    if ds == "k1":
        argv += ["--qas-per-author", int(cfg.get("qas_per_author") or 4)]
    else:
        argv += ["--k3-members", int(cfg.get("k3_members") or 1000), "--k3-nonmembers", int(cfg.get("k3_nonmembers") or 10000)]
    if plan["source"] == "retrain":
        argv.append("--save-lora")
    if args.smoke:
        argv += ["--n-boot", 50]
    t0 = time.time()
    m.MODELS = tuple(m.MODELS) + (alias,)
    m.DEFAULT_STEPS["dense"] = list(E)
    m.LORA_TARGETS["dense"] = list(ffc.ATTN_TARGETS)
    m.load_looped_model = loader
    m.train_lora = train_saved if plan["source"] == "saved" else train_retrain
    m.extract_features = extract_dual
    if args.smoke:
        m.build_data = build_smoke
    try:
        pc.run_phase1(argv)
    finally:
        for k, v in saved.items():
            setattr(m, k, v)
        m.DEFAULT_STEPS.clear()
        m.DEFAULT_STEPS.update(saved_steps)
        m.LORA_TARGETS.clear()
        m.LORA_TARGETS.update(saved_tgt)
    ad = holder.pop("adapter", None)
    lens_check = dict(ad.lens_check) if ad is not None else None
    del ad
    torch.cuda.empty_cache()

    repro = {}
    if plan["source"] == "saved":  # raw lens on the saved adapter must reproduce the Phase 4 features
        for e in eps:
            a, b = out_dir / f"rawlens_features_ft_native_ep{e}.npz", Path(plan["p4_dir"]) / f"features_ft_native_ep{e}.npz"
            if a.exists() and b.exists():
                fa, fb = m.Feats.load(a), m.Feats.load(b)
                pos = {str(k): i for i, k in enumerate(fb.item_ids)}
                idx = np.array([pos[str(k)] for k in fa.item_ids])
                ca = [fa.names.index(f"nll_r{r}_mean") for r in E]
                repro[str(e)] = {"max_abs_diff_nll_r_mean": float(np.abs(fa.X[:, ca] - fb.X[idx][:, ca]).max()),
                                 "n_items": len(idx)}  # fmt: skip
    js = json.loads(rj.read_text())
    js["phase5"] = {"script": "phase5_tuned_lens_ff", "version": VERSION, "complete": True, "epochs": eps,
                    "plan": plan, "lens": str(lens_path), "lens_sha1": lens_sha, "probe_layers": layers, "E": E,
                    "readout": {str(r): ("identity (native)" if L == nL else f"tuned lens T_{L}")
                                for r, L in enumerate(layers, 1)},
                    "lens_check": lens_check, "raw_lens_files_written": raw_written, "bases_linked": linked,
                    "raw_repro_vs_phase4": repro, "smoke": bool(args.smoke), "runtime_s": round(time.time() - t0, 1)}  # fmt: skip
    pc.write_json_atomic(js, rj)
    print(f"[features] {out_dir.name}: done in {time.time() - t0:.0f}s; repro {repro}", flush=True)
    return out_dir


# ============================================================================================ E0


def condense(rep: dict) -> dict:
    import make_acl_tables as mat  # noqa: PLC0415  (read-only; pure JSON helpers)

    al, E = rep["aliases"], rep["lens_steps"]
    met = rep["metrics"]
    pt = lambda n: met[n]["auroc"]["point"] if n in met else None  # noqa: E731
    c = rep["comparisons"][COMP_BEST]["auroc"]
    d = {"d": c["delta"], "ci": c["ci95"], "p": c["p_one_sided"], "blind": c.get("blind_delta"), "did": c.get("did"),
         "did_ci": c.get("did_ci95"), "did_p": c.get("did_p_one_sided")}  # fmt: skip
    pd_ = (rep["comparisons"].get(COMP_PD) or {}).get("auroc") or {}
    sg = rep.get("step_gaps", {})
    out = {"n": rep["n"], "n_neg": rep["n_neg"], "min_resolvable_fpr": rep["min_resolvable_fpr"],
           "looptrace_auroc": pt("looptrace_full"), "looptrace_ci95": met["looptrace_full"]["auroc"]["ci95"],
           "best_single_any": al["best_single_any"], "best_single_auroc": pt(al["best_single_any"]),
           "single_auroc_by_step": {r: pt(f"single_r{r}") for r in E},
           "neg_nll_auroc_by_step": {r: pt(f"neg_nll_r{r}") for r in E},
           "permuted_dim_auroc": pt("permuted_dim"), "bb_loss_auroc": pt("bb_loss"), "oracle_ref_auroc": pt("oracle_ref"),
           "blind_looptrace_auroc": (rep.get("blind_metrics") or {}).get("looptrace_full", {}).get("auroc", {}).get("point"),
           "delta_best": d, "delta_pd": {k: pd_.get(k) for k in ("delta", "ci95", "did", "did_ci95", "did_p_one_sided")},
           "verdict": mat.verdict(d), "prereg_robust": mat.prereg_robust(d),
           "looptrace_tpr_at_1pct_fpr": (met["looptrace_full"].get("tpr_at_1pct_fpr") or {}).get("point"),
           "readout_nll_by_step": {r: {k: sg.get(str(r), {}).get(k) for k in ("member_nll", "nonmember_nll",
                                                                              "base_member_nll", "base_nonmember_nll")}
                                   for r in E},
           "readout_ppl_base_nonmember_by_step": {r: math.exp(min(sg[str(r)]["base_nonmember_nll"], 50))
                                                  for r in E if sg.get(str(r), {}).get("base_nonmember_nll") is not None}}  # fmt: skip
    return out


def phase4_reference(alias: str, ds: str, K: int, seed: int, ep: int) -> Optional[dict]:
    key = f"{DS[ds][2]}/phase4_ff_{DS[ds][1]}_{alias}_k{K}_s{seed}/native_ep{ep}"
    p = pc.runs_dir() / "phase4_reeval_mia_cv" / "cache" / (re.sub(r"[^A-Za-z0-9_.-]+", "__", key) + ".json")
    if not p.exists():
        return None
    try:
        rep = json.loads(p.read_text())["result"]
        return {"e0_cache": str(p), **condense(rep)}
    except (KeyError, json.JSONDecodeError) as e:
        return {"e0_cache": str(p), "error": f"{type(e).__name__}: {e}"}


def stage_e0(args, run_dirs: List[Path]) -> dict:
    rvm, m = pc.rv(), pc.p1m()
    from contextlib import nullcontext  # noqa: PLC0415

    E0 = pc.E0_DEFAULTS
    n_boot = 100 if args.smoke else args.n_boot
    n_rep = 2 if args.smoke else E0["n_rep"]
    alphas = (0.5, 0.7, 1.0)
    out: Dict[str, dict] = {}
    if args.n_jobs > 1:
        from joblib import Parallel  # noqa: PLC0415

        ctx = Parallel(n_jobs=args.n_jobs, backend="loky", max_nbytes="1M")
    else:
        ctx = nullcontext(None)
    with ctx as par:
        runner = rvm.Runner(par)
        blind_cache: Dict[str, object] = {}
        for rd in run_dirs:
            rj = rd / "results_native.json"
            if not rj.exists():
                continue
            js = json.loads(rj.read_text())
            blk = js.get("phase5") or {}
            if not blk.get("complete"):
                print(f"[e0] {rd.name}: features incomplete (skip)", flush=True)
                continue
            cfg = js.get("config", {})
            seed, C, nf = int(cfg.get("seed", 0)), float(cfg.get("lr_c", E0["C"])), int(cfg.get("n_folds", E0["n_splits"]))
            mt = re.match(r"^(k1|k3_enron10k)_(.+)_k(\d+)_s(\d+)$", rd.name)
            ds = "k1" if mt.group(1) == "k1" else "enron"
            alias, K = mt.group(2), int(mt.group(3))
            bt = sorted(rd.glob("features_base_R*_n*.npz"))
            br = sorted(rd.glob("rawlens_features_base_R*_n*.npz"))
            run = {"plan": blk.get("plan"), "lens_sha1": blk.get("lens_sha1"), "raw_repro_vs_phase4": blk.get("raw_repro_vs_phase4"),
                   "epochs": {}}  # fmt: skip
            for ep in blk["epochs"]:
                ent = {}
                for kind, ftp, bp in (("tuned", rd / f"features_ft_native_ep{ep}.npz", bt[0] if bt else None),
                                      ("raw_same_weights", rd / f"rawlens_features_ft_native_ep{ep}.npz", br[0] if br else None)):
                    if not ftp.exists() or bp is None:
                        continue
                    cp = rd / f"e0_{kind}_ep{ep}.json"
                    fp = hashlib.sha1(json.dumps([str(ftp), ftp.stat().st_size, int(ftp.stat().st_mtime), str(bp),
                                                  bp.resolve().stat().st_size, n_boot, n_rep, C, nf, seed, VERSION]).encode()).hexdigest()
                    if cp.exists():
                        try:
                            c = json.loads(cp.read_text())
                            if c.get("fingerprint") == fp:
                                ent[kind] = c["result"]
                                continue
                        except json.JSONDecodeError:
                            pass
                    t1 = time.time()
                    F, B = m.Feats.load(ftp), m.Feats.load(bp)
                    bk = f"{bp.resolve()}|{seed}|{C}|{nf}"
                    if bk not in blind_cache:
                        blind_cache[bk] = rvm.score_features(B, None, seed=seed, C=C, n_splits=nf, n_rep=n_rep,
                                                             fold_seed=E0["fold_seed"], lt_alphas=alphas, telemetry=False,
                                                             runner=runner)  # fmt: skip
                    rep, _ = rvm.evaluate_feats(F, B, seed=seed, C=C, n_splits=nf, n_rep=n_rep, fold_seed=E0["fold_seed"],
                                                n_boot=n_boot, boot_seed=0, lt_alphas=alphas, runner=runner,
                                                blind=blind_cache[bk])  # fmt: skip
                    res = condense(rep)
                    dump({"fingerprint": fp, "result": res}, cp)
                    ent[kind] = res
                    db = res["delta_best"]
                    print(f"[e0] {rd.name} ep{ep} {kind}: LT {res['looptrace_auroc']:.4f} best {res['best_single_any']} "
                          f"{res['best_single_auroc']:.4f} dBest {db['d']:+.4f} {db['ci']} DiD {db['did']:+.4f} "
                          f"p {db['did_p']:.3f} -> {res['verdict']} [{time.time() - t1:.0f}s]", flush=True)  # fmt: skip
                if not args.smoke:
                    ent["phase4_raw_original_run"] = phase4_reference(alias, ds, K, seed, ep)
                run["epochs"][str(ep)] = ent
            out[rd.name] = run
    return out


def table(e0: dict) -> dict:
    rows, counts = [], {}
    for rn, run in e0.items():
        for ep, ent in run["epochs"].items():
            row = {"run": rn, "epoch": int(ep)}
            for kind in ("tuned", "raw_same_weights", "phase4_raw_original_run"):
                r = ent.get(kind)
                if not r or "delta_best" not in r:
                    continue
                db = r["delta_best"]
                row[kind] = {"looptrace": r["looptrace_auroc"], "best": r["best_single_any"], "best_auroc": r["best_single_auroc"],
                             "delta_best": db["d"], "delta_best_ci": db["ci"], "did": db["did"], "did_ci": db["did_ci"],
                             "did_p": db["did_p"], "verdict": r["verdict"]}  # fmt: skip
                c = counts.setdefault(kind, {"robust": 0, "n": 0})
                c["robust"] += r["verdict"] == "robust"
                c["n"] += 1
            rows.append(row)
    return {"rows": rows, "robust_counts": counts}


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="smollm2-1.7b,olmo2-1b")
    p.add_argument("--domains", default="k1,enron", help="k1 (TOFU-Auth) and/or enron")
    p.add_argument("--seeds", default="0")
    p.add_argument("--n-probe", type=int, default=4, choices=(4, 8), help="K probed layers (main table: 4)")
    p.add_argument("--stage", default="all", choices=("lens", "features", "e0", "all"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--lens-train-steps", "--lens-steps", dest="lens_train_steps", type=int, default=1500)
    p.add_argument("--lens-bs", type=int, default=4)
    p.add_argument("--lens-seq-len", type=int, default=512)
    p.add_argument("--lens-lr", type=float, default=1e-3)
    p.add_argument("--lens-val-blocks", type=int, default=64)
    p.add_argument("--lens-seed", type=int, default=0)
    p.add_argument("--force-lens", action="store_true", help="retrain the lens even if lens.pt exists")
    p.add_argument("--lens-check-tol", type=float, default=0.5)
    p.add_argument("--ft-source", default="auto", choices=("auto", "saved", "retrain"))
    p.add_argument("--epochs-k1", default="3", help="TOFU epochs (main table 3 = the saved Phase 4 adapter)")
    p.add_argument("--epochs-enron", default="3,5", help="Enron epochs (ep3 adapter not saved -> retrain)")
    p.add_argument("--no-raw", action="store_true", help="skip the paired raw-lens re-extraction")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-jobs", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run into <out>/smoke (20 lens steps, ~48 items)")
    p.add_argument("--smoke-groups", type=int, default=6)
    p.add_argument("--smoke-train", type=int, default=32)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.lens_train_steps, a.lens_val_blocks, a.lens_seq_len = min(a.lens_train_steps, 20), 4, 256
        a.n_jobs = min(a.n_jobs, 4)
    return a


def main() -> None:
    args = parse_args()
    from loop_privacy.config import configure_cache_env  # noqa: PLC0415

    configure_cache_env()
    models = [s.strip() for s in args.models.split(",") if s.strip()]
    doms = [s.strip() for s in args.domains.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    bad = [x for x in models if x not in HF] + [x for x in doms if x not in DS]
    if bad:
        raise SystemExit(f"unknown models / domains {bad}")
    K = args.n_probe
    combos = [(a, d, s) for a in models for d in doms for s in seeds]

    if args.list:
        print(f"[list] out root: {root(args)}")
        for a in models:
            nL = n_layers_of(a)
            lp = root(args) / a / "lens.pt"
            print(f"  {a} ({HF[a]}): {nL} layers | K={K} readout layers {probe_layers(nL, K)} | translators at "
                  f"{lens_layers(nL)} (layer {nL} = identity) | lens.pt {'DONE' if lp.exists() else 'todo'}")
        for a, d, s in combos:
            pl = plan_source(args, a, d, K, s)
            pdir = Path(pl["p4_dir"])
            loras = sorted(str(x.relative_to(pdir)) for x in pdir.glob("lora_*/adapter_model.safetensors")) if pdir.exists() else []
            rd = root(args) / run_name(a, d, K, s)
            st = "todo"
            if (rd / "results_native.json").exists():
                st = "features DONE" if (json.loads((rd / "results_native.json").read_text()).get("phase5") or {}).get("complete") else "partial"
            e0 = sorted(x.name for x in rd.glob("e0_*.json"))
            print(f"  {run_name(a, d, K, s):34s} P4 dir {'yes' if pdir.exists() else 'NO'} | saved LoRA {loras or 'NONE'} "
                  f"(= final epoch {pl['saved_epoch']}) | requested ep {pl['epochs']} -> {pl['source'].upper()} | "
                  f"phase5: {st}; e0 {e0 or '-'}")  # fmt: skip
        return

    if args.stage in ("lens", "all"):
        for a in models:
            stage_lens(args, a)
    if args.stage in ("features", "all"):
        for a, d, s in combos:
            stage_features(args, a, d, K, s)
    if args.stage in ("e0", "all"):
        rds = [root(args) / run_name(a, d, K, s) for a, d, s in combos]
        e0 = stage_e0(args, rds)
        sp = root(args) / "summary.json"
        old = json.loads(sp.read_text()) if sp.exists() else {}
        runs = {**(old.get("runs") or {}), **e0}
        lens = {}
        for a in HF:
            le = root(args) / a / "lens_eval.json"
            if le.exists():
                j = json.loads(le.read_text())
                lens[a] = {"meta": j["meta"], "heldout": {L: {k: v[k] for k in ("kl_raw", "kl_tuned", "ppl_raw", "ppl_tuned")}
                                                          for L, v in j["eval_tuned"]["layers"].items()},
                           "final_ppl": j["eval_tuned"]["final_ppl"]}  # fmt: skip
        summ = {"meta": {"version": VERSION, "script": "phase5_tuned_lens_ff", "n_probe": K, "smoke": args.smoke,
                         "e0_protocol": f"phase3_reeval_mia_cv.evaluate_feats: SGKF(5) x {2 if args.smoke else 10}, "
                                        f"fold_seed 1000, C from config (0.3), cluster bootstrap "
                                        f"{100 if args.smoke else args.n_boot}, blind DiD (same lens on pre-FT features)",
                         "verdict_rule": "make_acl_tables.verdict: robust = CI(Delta_best) > 0 and DiD p < .05 and CI(DiD) > 0",
                         "kinds": {"tuned": "tuned-lens readout (this script)",
                                   "raw_same_weights": "raw logit lens, same weights / same run (paired control)",
                                   "phase4_raw_original_run": "Phase 4 E0 cache of the original phase4_ff run"}},
                "lens": lens, "table": table(runs), "runs": runs}  # fmt: skip
        dump(summ, sp)
        print(f"[e0] summary -> {sp}; robust counts {summ['table']['robust_counts']}", flush=True)


if __name__ == "__main__":
    main()
