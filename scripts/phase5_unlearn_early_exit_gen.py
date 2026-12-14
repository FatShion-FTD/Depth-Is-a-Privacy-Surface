#!/usr/bin/env python3
"""Early-exit generation evaluation: testing whether shallow residual memory of unlearned Ouro-1.4B rebounds at inference.

For each (split, seed) the script loads ONE Ouro-1.4B base, injects the LoRA structure once (the seed's Stage-0 target
LoRA, PeftModel.from_pretrained) and swaps checkpoints by copying LoRA tensors (exact key-set check):
  target_before   : Stage-0 target LoRA (no unlearning)            phase3_tofu_unlearning/target_*/target_lora
  retrain_gold    : retrain-from-scratch LoRA (forget never seen)  target dir of phase4_tofu_<split>_ouro-1.4b_retrain_gold_s<seed>
  <method>_<readout>: the selected utility-matched unlearned adapter of phase5_unlearning_utility_matched.py
                    (graddiff / npo x last / uniform_all; lr-1.5e-5 fallback if that run was selected)
Missing retrain / target LoRAs: --retrain-missing runs phase3_tofu_unlearning.py --retrain-only (Phase 4 recipe) into
<runs>/phase5_retrain_gold_<split>_s<seed> (a subprocess; Stage 0 saves target_lora).

Generation (greedy, --max-new tokens, Phase 3 prompt "Question: q\\nAnswer:" and Phase 3 answer post-processing) on
TOFU forget_fit (unlearning-train QAs), forget_heldout and holdout_heldout (never-trained authors) QAs, capped at
--max-per-subset items in QA-major order (every author covered), under the decoding modes
  full      : R = 4 loops, every token read out at step 4 (= fixed r4)
  thr{t}    : Ouro native Ponder-Gate early exit at cumulative exit probability t (loop_privacy.defenses.ouro_exit_policy,
              the Phase 2-4 halting implementation; per-token exit steps logged)
  r{k}      : the model truncated to k loops (k = 1..3; adapter.generate_at_step(num_steps=k))
Per generation: ROUGE-L recall / F1 vs the gold answer (Phase 3 rouge_l), mean exit step, valid tokens, empty flag,
distinct-2, repeated-3-gram rate and (fluency proxy, --base-nll) the mean NLL of the answer under the pre-LoRA base
model at full depth (PeftModel.disable_adapter). JSONL cache per (checkpoint@sha, mode, item): resumable.

Summary (<out-dir>/summary.json): per (split, seed, checkpoint, mode, subset) means; paired author-cluster bootstrap CI
of (a) checkpoint - retrain_gold at the same mode (leakage beyond the gold model) and (b) mode - full of the same
checkpoint (does early exit reveal more than full depth?); forget - holdout ROUGE gap; seed means.

Usage:
  python scripts/phase5_unlearn_early_exit_gen.py --list
  python scripts/phase5_unlearn_early_exit_gen.py --device cuda:0
  python scripts/phase5_unlearn_early_exit_gen.py --summarize-only
  python scripts/phase5_unlearn_early_exit_gen.py --smoke --device cuda:0     # 4 items x 2 modes, *_smoke dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import phase3_reeval_mia_cv as rv  # noqa: E402  (read-only)
import phase5_unlearning_utility_matched as um  # noqa: E402  (LoRA io, run naming, selected runs)

VERSION = "p5-eegen-v1"
MODES = ("full", "thr0.3", "thr0.5", "r1", "r2", "r3")
SUBSETS = ("forget_fit", "forget_heldout", "holdout_heldout")
UNLEARNED = tuple(f"{m}_{ro}" for ro in um.READOUTS for m in um.METHODS)
CKPTS = ("target_before", "retrain_gold") + UNLEARNED
_WORD = re.compile(r"[a-z0-9]+")


# ============================================================================================ checkpoints


def ckpt_dir(runs: Path, split: str, seed: int, ck: str, smoke: bool) -> Optional[Path]:
    if ck == "target_before":
        for d in (um.phase4_dir(runs, split, "last", seed), *sorted(runs.glob(f"{um.PREFIX}_{split}_*_s{seed}"))):
            p = um.lora_dir_of(d)
            if p is not None:
                return p
        return None
    if ck == "retrain_gold":
        return um.lora_dir_of(um.retrain_dir(runs, split, seed)) or um.lora_dir_of(runs / f"phase5_retrain_gold_{split}_s{seed}")
    m, ro = ck.split("_", 1)
    d = um.selected_run(runs, split, m, ro, seed, smoke)
    return (d / "adapter") if d is not None else None


def file_sig(lora_dir: Path) -> str:
    st = (lora_dir / "adapter_model.safetensors").stat()
    return hashlib.sha1(f"{lora_dir.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:8]


def retrain_missing(runs: Path, split: str, seed: int, device: str) -> None:
    out = runs / f"phase5_retrain_gold_{split}_s{seed}"
    cmd = [sys.executable, str(SCRIPTS_DIR / "phase3_tofu_unlearning.py"), "--split", split, "--model", um.MODEL,
           "--seed", str(seed), *um.P4_FLAGS, "--retrain-only", "--device", device, "--out-dir", str(out)]  # fmt: skip
    print(f"[eegen] retrain_gold missing -> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


# ============================================================================================ text metrics


def ngrams(w: List[str], n: int) -> List[tuple]:
    return [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]


def text_stats(pred: str) -> dict:
    w = _WORD.findall(pred.lower())
    b, t = ngrams(w, 2), ngrams(w, 3)
    return {"n_words": len(w), "empty": len(w) == 0, "distinct2": len(set(b)) / len(b) if b else None,
            "rep3": 1 - len(set(t)) / len(t) if t else None}  # fmt: skip


def mean_or_none(v) -> Optional[float]:
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


# ============================================================================================ generation


def run_generation(runs: Path, out_dir: Path, args) -> None:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415

    import phase3_tofu_unlearning as p3  # noqa: PLC0415  (read-only: data, encoding, rouge_l)
    from loop_privacy.config import configure_cache_env  # noqa: PLC0415
    from loop_privacy.defenses import ExitLog, ouro_exit_policy, token_weighted_exit  # noqa: PLC0415
    from loop_privacy.defenses.runtime import iter_batches, pad_token_id, run_forward, stop_token_ids  # noqa: PLC0415
    from loop_privacy.models import RecordSpec, load_looped_model  # noqa: PLC0415

    from phase4_halting_expanded import GenStore  # noqa: PLC0415  (read-only JSONL store)

    configure_cache_env()
    torch.manual_seed(0)
    rows = p3.load_tofu_full()
    adapter, pm, lora, cur_struct = None, None, None, None
    for split in args.splits:
        for seed in args.seeds:
            T = um.read_json(um.retrain_dir(runs, split, seed) / "unlearning_results.json")
            if T is None and args.retrain_missing:
                retrain_missing(runs, split, seed, args.device)
            dirs = {ck: ckpt_dir(runs, split, seed, ck, args.smoke) for ck in args.ckpts}
            if dirs.get("retrain_gold") is None and args.retrain_missing and "retrain_gold" in args.ckpts:
                retrain_missing(runs, split, seed, args.device)
                dirs["retrain_gold"] = ckpt_dir(runs, split, seed, "retrain_gold", args.smoke)
            T = T or um.read_json(runs / f"phase5_retrain_gold_{split}_s{seed}" / "unlearning_results.json")
            if T is None or dirs.get("target_before") is None:
                warnings.warn(f"{split} s{seed}: no retrain / target run; skipped")
                continue
            fit_qas = int(rv.g(T, "args", "fit_qas", default=12))
            forget, holdout = T["authors"]["forget"], T["authors"]["holdout"]
            S = {"forget_fit": p3.author_items(rows, forget, range(fit_qas), 1, "forget"),
                 "forget_heldout": p3.author_items(rows, forget, range(fit_qas, p3.QAS_PER_AUTHOR), 1, "forget"),
                 "holdout_heldout": p3.author_items(rows, holdout, range(fit_qas, p3.QAS_PER_AUTHOR), 0, "holdout")}  # fmt: skip
            S = {k: sorted(v, key=lambda it: (it.meta["qa_offset"], it.meta["author_id"]))[: args.max_per_subset]
                 for k, v in S.items() if k in args.subsets}  # fmt: skip
            if adapter is None:
                adapter = load_looped_model(um.MODEL, device=args.device, dtype=torch.bfloat16)
                tok, R = adapter.tokenizer, int(adapter.default_steps)
                pad, stops = pad_token_id(adapter), stop_token_ids(tok)
                pm = PeftModel.from_pretrained(adapter.model, str(dirs["target_before"]))
                adapter.model.eval()
                lora = {n: p for n, p in adapter.model.named_parameters() if "lora_" in n}
                cur_struct = dirs["target_before"]
                print(f"[eegen] LoRA structure from {cur_struct}: {len(lora)} tensors", flush=True)
            encs = {it.item_id: p3.encode_item(tok, it, 256) for v in S.values() for it in v}
            items = [(sub, it) for sub, v in S.items() for it in v if encs[it.item_id] is not None]
            store = GenStore(out_dir / f"{split}_s{seed}" / "generations.jsonl")
            for ck in args.ckpts:
                ld = dirs.get(ck)
                if ld is None:
                    print(f"[eegen] {split} s{seed} {ck}: checkpoint not available (pending) -> skipped", flush=True)
                    continue
                sig = file_sig(ld)
                st = um.load_lora_state(ld, list(lora))
                with torch.no_grad():
                    for n, p in lora.items():
                        p.copy_(st[n].to(device=p.device, dtype=p.dtype))
                del st
                for mode in args.modes:
                    todo = [(s, it) for s, it in items if store.get(f"{ck}@{sig}|{mode}|{it.item_id}") is None]
                    if not todo:
                        continue
                    t0 = time.time()
                    for b0 in range(0, len(todo), args.bs):
                        chunk = todo[b0 : b0 + args.bs]
                        prompts = [list(encs[it.item_id].ids[: encs[it.item_id].ans_start]) for _, it in chunk]
                        (_, ids, am), = list(iter_batches(adapter, prompts, len(prompts)))
                        log = None
                        kw = dict(max_new_tokens=args.max_new, attention_mask=am, do_sample=False, pad_token_id=pad)
                        if mode.startswith("thr"):
                            log = ExitLog()
                            with ouro_exit_policy(adapter, float(mode[3:]), None, log):
                                res = adapter.generate_at_step(ids, R, force_last_step_exit=False, **kw)
                        else:
                            res = adapter.generate_at_step(ids, R if mode == "full" else int(mode[1:]), **kw)
                        new = res[:, ids.shape[1]:].cpu()
                        exits = token_weighted_exit(log.drain(), new, stops, 0) if log is not None else None
                        preds = []
                        for b in range(new.shape[0]):
                            nt = new[b].tolist()
                            k = next((j for j, t in enumerate(nt) if int(t) in stops), len(nt))
                            txt = tok.decode(nt[:k], skip_special_tokens=True).lstrip()
                            preds.append((k, txt.split("\n")[0].split("Question:")[0].strip()))
                        bnll = [None] * len(chunk)
                        if args.base_nll:
                            seqs, spans = [], []
                            for (_, it), (_, pred) in zip(chunk, preds):
                                pre = list(encs[it.item_id].ids[: encs[it.item_id].ans_start])
                                ans = tok.encode(" " + pred, add_special_tokens=False) if pred else []
                                seqs.append(pre + ans)
                                spans.append((len(pre), len(ans)))
                            keep = [j for j, (_, n) in enumerate(spans) if n > 0]
                            if keep:
                                (_, bid, bam), = list(iter_batches(adapter, [seqs[j] for j in keep], len(keep)))
                                with torch.no_grad(), pm.disable_adapter():
                                    tr = run_forward(adapter, bid, bam, R, RecordSpec(lens_steps=[R], step_states=False), [])
                                nll, W = tr.step_token_nll[R], bid.shape[1]
                                for b, j in enumerate(keep):
                                    a0, n = spans[j]
                                    off = W - len(seqs[j])
                                    bnll[j] = float(nll[b, off + a0 - 1 : off + a0 + n - 1].float().mean())
                        for j, ((sub, it), (k, pred)) in enumerate(zip(chunk, preds)):
                            rec_, f1 = p3.rouge_l(pred, it.answer)
                            ex = exits[j] if exits is not None else [R if mode == "full" else int(mode[1:])] * max(k, 1)
                            store.put({"key": f"{ck}@{sig}|{mode}|{it.item_id}", "ckpt": ck, "sig": sig, "lora": str(ld),
                                       "mode": mode, "item_id": it.item_id, "subset": sub, "author": it.entity_id,
                                       "pred": pred, "ref": it.answer, "rougeL_recall": rec_, "rougeL_f1": f1,
                                       "n_tokens": k, "exit_mean": float(np.mean(ex)) if ex else None,
                                       "base_nll": bnll[j], **text_stats(pred)})  # fmt: skip
                    print(f"[eegen] {split} s{seed} {ck:22s} {mode:7s} {len(todo)} gens [{time.time() - t0:.0f}s]", flush=True)
            store.close()


# ============================================================================================ summary (CPU)


def paired_boot(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> dict:
    d = a - b
    mem = rv.group_members(groups)
    draws = np.random.default_rng(seed).integers(0, len(mem), (n_boot, len(mem)))
    bt = np.array([d[np.concatenate([mem[k] for k in dr])].mean() for dr in draws])
    return {"diff": float(d.mean()), "ci95": np.percentile(bt, [2.5, 97.5]).tolist(), "n": int(len(d))}


def summarize(out_dir: Path, args) -> dict:
    out: dict = {"meta": {"version": VERSION, "modes": args.modes, "ckpts": args.ckpts, "subsets": args.subsets,
                          "max_per_subset": args.max_per_subset, "max_new": args.max_new, "n_boot": args.n_boot,
                          "note": "diff_vs_retrain = checkpoint - retrain_gold at the same mode (paired items, author "
                                  "bootstrap); diff_vs_full = mode - full of the same checkpoint. ROUGE-L recall > "
                                  "retrain on forget subsets = leakage beyond the gold model."},
                 "cells": {}, "seed_mean": {}}  # fmt: skip
    fields = ("rougeL_recall", "rougeL_f1", "exit_mean", "n_tokens", "base_nll", "distinct2", "rep3", "empty")
    for sd in sorted(out_dir.glob("*_s*/generations.jsonl")):
        recs = list(__import__("phase4_halting_expanded").load_records(sd).values())
        # newest adapter signature per checkpoint only (a re-selected adapter supersedes older generations)
        sig_of = {r["ckpt"]: r["sig"] for r in recs}  # file order: the last written signature wins
        tab: Dict[tuple, Dict[str, dict]] = {}
        for r in recs:
            if r["sig"] == sig_of[r["ckpt"]]:
                tab.setdefault((r["ckpt"], r["mode"], r["subset"]), {})[r["item_id"]] = r
        cell_key = sd.parent.name
        C = out["cells"].setdefault(cell_key, {})
        for (ck, mode, sub), d in sorted(tab.items()):
            ids = sorted(d)
            ent = {"n": len(ids), **{f: mean_or_none([d[i].get(f) for i in ids]) for f in fields}}
            y = lambda dd, f="rougeL_recall": np.array([float(dd[i][f]) for i in ids])  # noqa: E731
            g = np.array([d[i]["author"] for i in ids])
            ref = tab.get(("retrain_gold", mode, sub))
            if ck != "retrain_gold" and ref and set(ref) >= set(ids):
                ent["diff_vs_retrain_rougeL"] = paired_boot(y(d), y(ref), g, args.n_boot, 0)
            full = tab.get((ck, "full", sub))
            if mode != "full" and full and set(full) >= set(ids):
                ent["diff_vs_full_rougeL"] = paired_boot(y(d), y(full), g, args.n_boot, 0)
            C.setdefault(ck, {}).setdefault(mode, {})[sub] = ent
        for ck, md in C.items():
            for mode, ss in md.items():
                if "forget_heldout" in ss and "holdout_heldout" in ss:
                    ss["forget_minus_holdout_rougeL"] = ss["forget_heldout"]["rougeL_recall"] - ss["holdout_heldout"]["rougeL_recall"]
    agg: dict = {}
    for cell, C in out["cells"].items():
        split = cell.rsplit("_s", 1)[0]
        for ck, md in C.items():
            for mode, ss in md.items():
                for sub, ent in ss.items():
                    if not isinstance(ent, dict):
                        continue
                    a = agg.setdefault(split, {}).setdefault(ck, {}).setdefault(mode, {}).setdefault(sub, {})
                    for f in ("rougeL_recall", "exit_mean", "base_nll", "distinct2"):
                        a.setdefault(f, []).append(ent.get(f))
                    for k in ("diff_vs_retrain_rougeL", "diff_vs_full_rougeL"):
                        if k in ent:
                            a.setdefault(k, []).append(ent[k]["diff"])
    out["seed_mean"] = {sp: {ck: {mo: {sub: {f: {"mean": mean_or_none(v), "per_seed": v} for f, v in d.items()}
                                           for sub, d in ss.items()} for mo, ss in md.items()} for ck, md in cd.items()}
                        for sp, cd in agg.items()}  # fmt: skip
    rv.dump(out, out_dir / "summary.json")
    print(f"[eegen] summary -> {out_dir / 'summary.json'}", flush=True)
    for sp, cd in out["seed_mean"].items():
        for ck in cd:
            line = " ".join(f"{mo}:{rv.g(cd, ck, mo, 'forget_heldout', 'rougeL_recall', 'mean', default=float('nan')) or float('nan'):.3f}"
                            for mo in args.modes if mo in cd[ck])
            print(f"  {sp} {ck:22s} forget_heldout ROUGE-L {line}")
    return out


# ============================================================================================ main


def list_status(runs: Path, out_dir: Path, args) -> None:
    for split in args.splits:
        for seed in args.seeds:
            st = []
            for ck in args.ckpts:
                d = ckpt_dir(runs, split, seed, ck, args.smoke)
                st.append(f"{ck}={'OK' if d else 'MISSING'}")
            gp = out_dir / f"{split}_s{seed}" / "generations.jsonl"
            n = sum(1 for _ in gp.open()) if gp.exists() else 0
            print(f"  {split} s{seed}: {' '.join(st)} | cached generations {n}")
    print(f"  modes {args.modes} | subsets {args.subsets} (<= {args.max_per_subset} each) | out {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--out-dir", default=None, help="default <runs>/phase5_unlearn_early_exit_gen")
    p.add_argument("--splits", default=",".join(um.SPLITS))
    p.add_argument("--seeds", default=",".join(map(str, um.SEEDS)))
    p.add_argument("--ckpts", default=",".join(CKPTS))
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--subsets", default=",".join(SUBSETS))
    p.add_argument("--max-per-subset", type=int, default=80)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--no-base-nll", dest="base_nll", action="store_false")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--retrain-missing", action="store_true", help="re-train absent retrain_gold LoRAs (Phase 4 recipe)")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="forget05 s0, target_before + smoke graddiff_last, 4 items, full/thr0.5")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    for k in ("splits", "ckpts", "modes", "subsets"):
        setattr(a, k, [x.strip() for x in getattr(a, k).split(",") if x.strip()])
    a.seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    bad = [m for m in a.modes if not re.fullmatch(r"full|thr0?\.\d+|r[1-9]", m)] + [c for c in a.ckpts if c not in CKPTS]
    if bad:
        raise SystemExit(f"unknown modes / checkpoints {bad}")
    if a.smoke:
        a.splits, a.seeds, a.ckpts, a.modes = ["forget05"], [0], ["target_before", "graddiff_last"], ["full", "thr0.5"]
        a.subsets, a.max_per_subset, a.max_new, a.n_boot = ["forget_heldout"], 4, 24, 50
    return a


def main() -> None:
    args = parse_args()
    runs = Path(args.runs_dir) if args.runs_dir else um.default_runs()
    out_dir = Path(args.out_dir) if args.out_dir else runs / ("phase5_unlearn_early_exit_gen" + ("_smoke" if args.smoke else ""))
    if args.list:
        list_status(runs, out_dir, args)
        return
    if not args.summarize_only:
        run_generation(runs, out_dir, args)
    summarize(out_dir, args)


if __name__ == "__main__":
    main()
