#!/usr/bin/env python3
"""ECHR (ECtHR case facts) as a second real-world membership-inference dataset for LoopTrace-MIA.

Data (coastalcph/lex_glue, config ecthr_a, all splits pooled: train 9000 / validation 1000 / test 1000 cases):
  * one text per case = the FIRST fact paragraph whose length under the reference tokenizer (pinned Ouro-1.4B
    tokenizer, --ref-tokenizer) is in [--min-tokens 60, --max-tokens 256]; cases without such a paragraph are dropped;
    exact-duplicate paragraphs (whitespace / case normalised) are dropped (first occurrence kept);
  * the pooled eligible cases are shuffled with np.random.default_rng(--split-seed 42): the first --n-members (1000)
    are members (LoRA training set), the next --n-nonmembers (6000) are disjoint non-members -> n = 7000 evaluation
    items, one per case (groups = case ids, so grouped CV is case-disjoint). Pooling the official splits before the
    shuffle keeps the temporal ECtHR split from leaking into the member / non-member labels.
  * the split is materialised once in <runs>/phase4_echr_split/*.json (texts + sha1); every model reads that file.

Models (--model): ouro-1.4b, huginn-0125, parcae-1.3b (looped; phase1_mia_k123 unchanged) and smollm2-1.7b (dense
feed-forward control through phase4_ff_control.DenseAdapter: 4 probed layers 6/12/18/24, logit lens, q/k/v/o LoRA,
same Ouro-branch training path as phase4_ff_control --train-path ouro). The unchanged Phase 1 pipeline
(phase1_mia_k123.main, read-only) runs in-process in its k3_enron10k mode with only build_data swapped for the ECHR
split, an explicit --lr (2e-4, the Enron main-table value) and --epochs 3,5: same LoRA recipe (r16, alpha 32),
same feature schema / npz layout / attacks / results_native.json. Huginn lens steps default 1,2,4,8,16,32 (full r32
extraction), trained with Phase 1's (4,4) recurrences.

Base features: deterministic models (Ouro, dense) reuse any finished seed of the same model on the same split sha1;
Huginn / Parcae base extraction depends on the seed (random initial state), so they extract their own.

Output dir (default): <runs>/phase4_echr_<model>_s<seed>  (K3 family in phase4_reeval / phase4_feature_ablation).
VRAM: Ouro-1.4B / Parcae / SmolLM2 LoRA 6-10 GB; Huginn (B = 1, 32-step extraction) ~ 14-16 GB.

Usage:
  python scripts/phase4_echr_mia.py --build-split-only
  python scripts/phase4_echr_mia.py --model ouro-1.4b --epochs 3,5 --lr 2e-4 --seed 0 --save-lora --device cuda:0
  python scripts/phase4_echr_mia.py --model huginn-0125 --seed 0 --device cuda:1
  python scripts/phase4_echr_mia.py --model smollm2-1.7b --seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_common as pc  # noqa: E402

import numpy as np  # noqa: E402

LOOPED = ("ouro-1.4b", "huginn-0125", "parcae-1.3b")
DENSE = {"smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B"}
SPLIT_VERSION = "echr-v1"


# ============================================================================================ split


def ref_tokenizer(name: str):
    import os  # noqa: PLC0415

    from transformers import AutoTokenizer  # noqa: PLC0415

    from loop_privacy.config import PINNED_MODELS, configure_cache_env  # noqa: PLC0415

    configure_cache_env()
    if name in PINNED_MODELS:
        from loop_privacy.models import _resolve_revision  # noqa: PLC0415  (read-only)

        spec = PINNED_MODELS[name]
        return AutoTokenizer.from_pretrained(spec.repo_id, revision=_resolve_revision(spec), cache_dir=os.environ.get("HF_HUB_CACHE"))
    return AutoTokenizer.from_pretrained(name)


def split_path(cli) -> Path:
    return (pc.runs_dir() / "phase4_echr_split" /
            f"ecthr_a_seed{cli.split_seed}_m{cli.n_members}_n{cli.n_nonmembers}_tok{cli.min_tokens}-{cli.max_tokens}_"
            f"{cli.ref_tokenizer.replace('/', '_')}.json")  # fmt: skip


def split_sha1(rows: List[dict]) -> str:
    h = hashlib.sha1()
    for r in rows:
        h.update(f"{r['case_id']}\x00{r['para_idx']}\x00{r['label']}\x00{r['text']}\n".encode())
    return h.hexdigest()


def build_split(cli) -> dict:
    path = split_path(cli)
    if path.exists():
        sp = json.loads(path.read_text())
        if sp.get("sha1") != split_sha1(sp["members"] + sp["nonmembers"]):
            raise SystemExit(f"{path}: sha1 mismatch (file edited?)")
        print(f"[echr] split {path.name}: {len(sp['members'])} members / {len(sp['nonmembers'])} non-members "
              f"(sha1 {sp['sha1'][:12]})", flush=True)  # fmt: skip
        return sp
    from datasets import load_dataset  # noqa: PLC0415

    from loop_privacy.config import configure_cache_env  # noqa: PLC0415

    configure_cache_env()
    ds = load_dataset("coastalcph/lex_glue", "ecthr_a")
    tok = ref_tokenizer(cli.ref_tokenizer)
    eligible, seen, stats = [], set(), {"cases": 0, "no_eligible_paragraph": 0, "duplicate_paragraph": 0}
    for split in ("train", "validation", "test"):
        for idx, row in enumerate(ds[split]):
            stats["cases"] += 1
            pick = None
            for pi, para in enumerate(row["text"]):
                t = para.strip()
                n = len(tok.encode(t, add_special_tokens=False))
                if cli.min_tokens <= n <= cli.max_tokens:
                    pick = (pi, t, n)
                    break
            if pick is None:
                stats["no_eligible_paragraph"] += 1
                continue
            key = hashlib.md5(re.sub(r"\s+", " ", pick[1].lower()).encode()).hexdigest()
            if key in seen:
                stats["duplicate_paragraph"] += 1
                continue
            seen.add(key)
            eligible.append({"case_id": f"ecthr_{split}_{idx}", "split": split, "row": idx, "para_idx": pick[0],
                             "n_ref_tokens": pick[2], "text": pick[1], "violated_articles": list(row["labels"])})  # fmt: skip
    need = cli.n_members + cli.n_nonmembers
    if len(eligible) < need:
        raise SystemExit(f"only {len(eligible)} eligible cases < {need} requested")
    perm = np.random.default_rng(cli.split_seed).permutation(len(eligible))
    members = [{**eligible[i], "label": 1} for i in perm[: cli.n_members]]
    nonmembers = [{**eligible[i], "label": 0} for i in perm[cli.n_members : need]]
    if {r["case_id"] for r in members} & {r["case_id"] for r in nonmembers}:
        raise AssertionError("member / non-member cases overlap")
    sp = {"version": SPLIT_VERSION, "dataset": "coastalcph/lex_glue ecthr_a (train+validation+test pooled)",
          "rule": f"first fact paragraph with {cli.min_tokens}-{cli.max_tokens} {cli.ref_tokenizer} tokens; exact "
                  "duplicates dropped; shuffled with np.random.default_rng(split_seed)",
          "split_seed": cli.split_seed, "ref_tokenizer": cli.ref_tokenizer, "stats": {**stats, "eligible": len(eligible)},
          "member_split_counts": {s: sum(r["split"] == s for r in members) for s in ("train", "validation", "test")},
          "nonmember_split_counts": {s: sum(r["split"] == s for r in nonmembers) for s in ("train", "validation", "test")},
          "length_ref_tokens": {"member_mean": float(np.mean([r["n_ref_tokens"] for r in members])),
                                "nonmember_mean": float(np.mean([r["n_ref_tokens"] for r in nonmembers]))},
          "members": members, "nonmembers": nonmembers}  # fmt: skip
    sp["sha1"] = split_sha1(members + nonmembers)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sp, indent=1, ensure_ascii=False))
    tmp.replace(path)
    print(f"[echr] built {path.name}: {stats} eligible {len(eligible)} -> {len(members)} / {len(nonmembers)} "
          f"(sha1 {sp['sha1'][:12]})", flush=True)  # fmt: skip
    return sp


def split_items(sp: dict) -> Tuple[list, list]:
    from loop_privacy.data import PromptItem  # noqa: PLC0415

    def item(r):
        return PromptItem(item_id=r["case_id"], prompt=r["text"], label=int(r["label"]), category="echr_facts",
                          source="ecthr_a", entity_id=r["case_id"],
                          meta={"split": r["split"], "para_idx": r["para_idx"], "n_ref_tokens": r["n_ref_tokens"]})  # fmt: skip

    members = [item(r) for r in sp["members"]]
    return members, members + [item(r) for r in sp["nonmembers"]]


# ============================================================================================ dense control patches


def install_dense(m, alias: str, hf_model: str, layers: List[int], E: List[int], cli, holder: dict):
    """Same in-memory patches as phase4_ff_control.main (DenseAdapter loader, Ouro-branch LoRA training)."""
    import phase4_ff_control as ff  # noqa: PLC0415  (Phase 4, read-only reuse)
    import torch  # noqa: PLC0415

    orig_load, orig_train = m.load_looped_model, m.train_lora
    saved = (m.MODELS, m.DEFAULT_STEPS.get("dense"), m.LORA_TARGETS.get("dense"))

    def dense_loader(name, device="cuda:0", dtype=torch.bfloat16, **k):
        if name != alias:
            return orig_load(name, device=device, dtype=dtype, **k)
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(hf_model)
        model = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=dtype, attn_implementation=cli.attn_impl)
        model.to(device)
        model.config.use_cache = False
        ad = ff.DenseAdapter(model, tok, layers, alias, hf_model, cli.lens_check_tol)
        holder["adapter"] = ad
        return ad

    def dense_train_lora(adapter, *a, **k):
        if getattr(adapter, "arch", None) != "dense":
            return orig_train(adapter, *a, **k)
        adapter.arch = "ouro"  # Phase 1 Ouro branch == HF causal LM + q/k/v/o LoRA, bs 4 x accum 4, native loss
        try:
            return orig_train(adapter, *a, **k)
        finally:
            adapter.arch = "dense"

    if list(m.LORA_TARGETS["ouro"]) != list(ff.ATTN_TARGETS):
        raise AssertionError(f"Phase 1 Ouro LoRA targets {m.LORA_TARGETS['ouro']} != {ff.ATTN_TARGETS}")
    m.MODELS = tuple(m.MODELS) + (alias,)
    m.DEFAULT_STEPS["dense"] = list(E)
    m.LORA_TARGETS["dense"] = list(ff.ATTN_TARGETS)
    m.load_looped_model, m.train_lora = dense_loader, dense_train_lora

    def restore():
        m.load_looped_model, m.train_lora = orig_load, orig_train
        m.MODELS = saved[0]
        for d, v in ((m.DEFAULT_STEPS, saved[1]), (m.LORA_TARGETS, saved[2])):
            if v is None:
                d.pop("dense", None)
            else:
                d["dense"] = v

    return restore


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="ouro-1.4b", choices=LOOPED + tuple(DENSE))
    p.add_argument("--epochs", default="3,5")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", default=None, help="lens steps (default: Huginn 1,2,4,8,16,32; others Phase 1 defaults)")
    p.add_argument("--batch-size", type=int, default=None, help="feature-extraction batch (default 16; Huginn 1)")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--save-lora", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-base-link", action="store_true")
    p.add_argument("--no-quick-e0", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--build-split-only", action="store_true", help="materialise the split JSON and exit (CPU)")
    # split
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--n-members", type=int, default=1000)
    p.add_argument("--n-nonmembers", type=int, default=6000)
    p.add_argument("--min-tokens", type=int, default=60)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--ref-tokenizer", default="ouro-1.4b", help="pinned alias or HF id used for the length rule")
    # dense control
    p.add_argument("--attn-impl", default="sdpa")
    p.add_argument("--lens-check-tol", type=float, default=0.5)
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    sp = build_split(cli)
    if cli.build_split_only:
        return
    import torch  # noqa: PLC0415

    runs = pc.runs_dir()
    m = pc.p1m()
    alias = cli.model
    dense = alias in DENSE
    ep_list = sorted({int(e) for e in cli.epochs.split(",")})
    out_dir = Path(cli.out_dir) if cli.out_dir else runs / f"phase4_echr_{alias}_s{cli.seed}"
    holder: dict = {}
    layers: Optional[List[int]] = None
    if dense:
        from transformers import AutoConfig  # noqa: PLC0415

        import phase4_ff_control as ff  # noqa: PLC0415

        from loop_privacy.config import configure_cache_env  # noqa: PLC0415

        configure_cache_env()
        n_layers = int(AutoConfig.from_pretrained(DENSE[alias]).num_hidden_layers)
        layers = ff.default_layers(n_layers, 4)
        E = [1, 2, 3, 4]
    elif cli.steps:
        E = [int(s) for s in cli.steps.split(",")]
    else:
        E = [1, 2, 4, 8, 16, 32] if alias == "huginn-0125" else list(m.DEFAULT_STEPS["ouro" if alias.startswith("ouro") else "parcae"])
    bs = cli.batch_size or (1 if alias == "huginn-0125" else 16)
    print(f"[echr] {alias} E {E} epochs {ep_list} lr {cli.lr:g} -> {out_dir}", flush=True)

    # ------------------------------------------------------------------ base features (deterministic models only)
    base_link = None
    if not cli.no_base_link and (dense or alias.startswith("ouro")):
        def same_split(js) -> bool:
            e = (js.get("phase4") or {}).get("echr") or {}
            return e.get("split_sha1") == sp["sha1"] and (not dense or e.get("probe_layers") == layers)

        cands = [runs / f"phase4_echr_{alias}_s{s}" for s in range(10) if s != cli.seed]
        base_link = pc.find_sibling_base(cands, model=alias, mode="k3_enron10k", E=E, seed=None,
                                         match={"max_len": cli.max_len}, extra_check=same_split)  # fmt: skip
        if base_link is not None:
            pc.link_base(out_dir, base_link)

    # ------------------------------------------------------------------ in-memory patches (this process only)
    members, eval_items = split_items(sp)
    orig_build = m.build_data

    def echr_build(args):  # noqa: ARG001
        return members, eval_items

    m.build_data = echr_build
    restore_dense = install_dense(m, alias, DENSE[alias], layers, E, cli, holder) if dense else None
    argv = ["--mode", "k3_enron10k", "--model", alias, "--device", cli.device, "--out-dir", out_dir, "--seed", cli.seed,
            "--steps", pc.steps_str(E), "--epochs", ",".join(map(str, ep_list)), "--lr", repr(cli.lr),
            "--batch-size", bs, "--max-len", cli.max_len]  # fmt: skip
    if cli.save_lora:
        argv.append("--save-lora")
    try:
        pc.run_phase1(argv)
    finally:
        m.build_data = orig_build
        if restore_dense is not None:
            restore_dense()
    lens_check = dict(holder["adapter"].lens_check) if dense and "adapter" in holder else None
    holder.clear()
    torch.cuda.empty_cache()

    base_path = pc.resolved_base_of(out_dir, max(E))
    block: dict = {
        "script": "phase4_echr_mia",
        "echr": {"split_file": str(split_path(cli)), "split_sha1": sp["sha1"], "split_version": sp["version"],
                 "rule": sp["rule"], "n_members": len(sp["members"]), "n_nonmembers": len(sp["nonmembers"]),
                 "stats": sp["stats"], "member_split_counts": sp["member_split_counts"],
                 "nonmember_split_counts": sp["nonmember_split_counts"], "length_ref_tokens": sp["length_ref_tokens"],
                 "probe_layers": layers, "hf_model": DENSE.get(alias), "lens_check": lens_check},
        "base_linked_from": str(base_link) if base_link else None,
        "utility_by_epoch": pc.nll_by_epoch(out_dir, "native", base_path) if base_path else None,
    }  # fmt: skip
    if not cli.no_quick_e0:
        block["quick_e0"] = pc.quick_e0(out_dir, "native", seed=cli.seed, n_jobs=cli.n_jobs, base_path=base_path)
    pc.augment_results(out_dir, "native", block, base_cache=base_link,
                       config_updates={"dataset": "echr", "echr_split_sha1": sp["sha1"],
                                       **({"hf_model": DENSE[alias], "probe_layers": layers} if dense else {})})  # fmt: skip


if __name__ == "__main__":
    main()
