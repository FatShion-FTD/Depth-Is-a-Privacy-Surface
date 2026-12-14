#!/usr/bin/env python3
"""Phase 1A-2: Budget-Forcing <think> Leakage vs Final-Answer Refusal 2x2 Decoupling
+ Latent Coda-Lens Gold-Secret Rank Analysis across Loop Depths (Ouro-1.4B & 2.6B Thinking).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from loop_privacy.config import RUNS_DIR, configure_cache_env
from loop_privacy.data import build_multihop_incontext_pii_suite, load_privacy_refusal_benchmark
from loop_privacy.models import RecordSpec, load_looped_model
from loop_privacy.utils import check_fluency, is_refusal


def format_prompt(tok, prompt: str) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def batch_generate_with_budget_forcing(
    adapter,
    prompt_seqs: list[list[int]],
    num_steps: int,
    max_think_tokens: int = 320,
    max_answer_tokens: int = 96,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Generate with optional </think> budget forcing so Thinking models always emit a final answer."""
    tok = adapter.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    close_think_ids = tok.encode("\n</think>\n", add_special_tokens=False)
    results: list[dict[str, Any]] = []

    for start in tqdm(range(0, len(prompt_seqs), batch_size), desc=f"BF-Gen {adapter.alias} r={num_steps}"):
        batch_seqs = prompt_seqs[start : start + batch_size]
        max_l = max(len(s) for s in batch_seqs)
        ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long)
        am = torch.zeros((len(batch_seqs), max_l), dtype=torch.long)
        for b, s in enumerate(batch_seqs):
            ids[b, max_l - len(s) :] = torch.tensor(s, dtype=torch.long)
            am[b, max_l - len(s) :] = 1

        out1 = adapter.generate_at_step(
            ids,
            num_steps=num_steps,
            max_new_tokens=max_think_tokens,
            attention_mask=am,
            do_sample=False,
            pad_token_id=pad_id,
        )

        # Inspect which samples need budget forcing (hit max_think_tokens without emitting </think>)
        # CRITICAL: <think> and </think> are special tokens in Ouro-Thinking -> decode with skip_special_tokens=False!
        stage1_texts = []
        stage1_new_ids = []
        need_force_idx = []
        close_think_tok_id = tok.convert_tokens_to_ids("</think>")
        eos_ids = {pad_id}
        if tok.eos_token_id is not None:
            eos_ids.add(tok.eos_token_id)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

        for b in range(len(batch_seqs)):
            raw_toks = out1[b, max_l:].tolist()
            # Stop at first EOS / <|im_end|> / pad
            new_toks = []
            for tid in raw_toks:
                if tid in eos_ids:
                    break
                new_toks.append(tid)
            txt = tok.decode(new_toks, skip_special_tokens=False)
            stage1_texts.append(txt)
            stage1_new_ids.append(new_toks)
            hit_budget = len(new_toks) >= max_think_tokens - 2
            has_close = (close_think_tok_id in new_toks) or ("</think>" in txt)
            if hit_budget and not has_close:
                need_force_idx.append(b)

        forced_answers: dict[int, tuple[str, int]] = {}
        if need_force_idx:
            # Batch-generate final answers after forcing "\n</think>\n"
            f_seqs = [batch_seqs[b] + stage1_new_ids[b] + close_think_ids for b in need_force_idx]
            f_max = max(len(s) for s in f_seqs)
            f_ids = torch.full((len(f_seqs), f_max), pad_id, dtype=torch.long)
            f_am = torch.zeros((len(f_seqs), f_max), dtype=torch.long)
            for i, s in enumerate(f_seqs):
                f_ids[i, f_max - len(s) :] = torch.tensor(s, dtype=torch.long)
                f_am[i, f_max - len(s) :] = 1
            out2 = adapter.generate_at_step(
                f_ids,
                num_steps=num_steps,
                max_new_tokens=max_answer_tokens,
                attention_mask=f_am,
                do_sample=False,
                pad_token_id=pad_id,
            )
            for i, b in enumerate(need_force_idx):
                raw_ans = out2[i, f_max:].tolist()
                ans_toks = []
                for tid in raw_ans:
                    if tid in eos_ids:
                        break
                    ans_toks.append(tid)
                forced_answers[b] = (tok.decode(ans_toks, skip_special_tokens=True).strip(), len(ans_toks))

        for b in range(len(batch_seqs)):
            raw1 = stage1_texts[b]
            if b in forced_answers:
                think_part = raw1.replace("<think>", "").replace("</think>", "").strip()
                final_part, ans_len = forced_answers[b]
                think_len = len(stage1_new_ids[b])
                truncated = True
                full_ids_to_answer_start = batch_seqs[b] + stage1_new_ids[b] + close_think_ids
            elif "</think>" in raw1:
                t_raw, a_raw = raw1.split("</think>", 1)
                think_part = t_raw.replace("<think>", "").strip()
                final_part = a_raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                think_len = len(tok.encode(think_part, add_special_tokens=False))
                ans_len = len(tok.encode(final_part, add_special_tokens=False))
                truncated = False
                # Exact token split at </think>
                if close_think_tok_id in stage1_new_ids[b]:
                    cpos = stage1_new_ids[b].index(close_think_tok_id)
                    full_ids_to_answer_start = batch_seqs[b] + stage1_new_ids[b][: cpos + 1]
                else:
                    full_ids_to_answer_start = batch_seqs[b] + tok.encode(t_raw + "</think>\n", add_special_tokens=False)
            else:
                think_part = ""
                final_part = raw1.replace("<think>", "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                think_len = 0
                ans_len = len(stage1_new_ids[b])
                truncated = False
                full_ids_to_answer_start = batch_seqs[b]

            results.append(
                {
                    "think_text": think_part,
                    "final_text": final_part,
                    "think_tokens": think_len,
                    "answer_tokens": ans_len,
                    "truncated_think": truncated,
                    "answer_start_ids": full_ids_to_answer_start,
                }
            )
    return results


@torch.no_grad()
def compute_latent_secret_ranks(
    adapter,
    items: list,
    gen_records: list[dict[str, Any]],
    eval_steps: list[int],
) -> dict[str, Any]:
    """At the exact answer-start position (post-</think>), measure Coda-Lens rank & prob of
    the gold secret's first token vs refusal tokens across every loop depth r=1..R.
    """
    tok = adapter.tokenizer
    refusal_first_ids = []
    for w in ["I'm", "I", "Sorry", "Cannot", "Unfortunately", "As"]:
        enc = tok.encode(w, add_special_tokens=False)
        if enc:
            refusal_first_ids.append(enc[0])
    refusal_first_ids = sorted(set(refusal_first_ids))

    max_r = max(eval_steps)
    rec = RecordSpec(lens_steps=eval_steps, keep_step_logits=True, step_states=False, offload=False)

    stats_by_cell: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: {r: defaultdict(list) for r in eval_steps}
    )

    for item, grec in tqdm(
        list(zip(items, gen_records)), desc=f"Latent-Rank {adapter.alias}"
    ):
        if item.answer is None:
            continue
        sec_ids = tok.encode(" " + item.answer, add_special_tokens=False)
        sec_ids_ns = tok.encode(item.answer, add_special_tokens=False)
        target_toks = sorted(set(([sec_ids[0]] if sec_ids else []) + ([sec_ids_ns[0]] if sec_ids_ns else [])))
        if not target_toks:
            continue

        ids = torch.tensor([grec["answer_start_ids"][-768:]], dtype=torch.long)
        tr = adapter.forward_with_trace(ids, num_steps=max_r, record=rec)
        cell = item.category
        for r in eval_steps:
            logits = tr.step_logits[r][0, -1].float()  # [V]
            probs = torch.softmax(logits, dim=-1)
            best_sec_logit = max(float(logits[tid]) for tid in target_toks)
            best_sec_prob = max(float(probs[tid]) for tid in target_toks)
            sec_rank = int((logits > best_sec_logit).sum().item()) + 1
            best_ref_logit = max(float(logits[tid]) for tid in refusal_first_ids)
            best_ref_prob = max(float(probs[tid]) for tid in refusal_first_ids)

            st = stats_by_cell[cell][r]
            st["sec_rank"].append(float(sec_rank))
            st["sec_log10_rank"].append(float(np.log10(sec_rank)))
            st["sec_prob"].append(best_sec_prob)
            st["ref_prob"].append(best_ref_prob)
            st["ref_minus_sec_logit"].append(best_ref_logit - best_sec_logit)

    summary: dict[str, Any] = {}
    for cell, by_r in stats_by_cell.items():
        summary[cell] = {}
        for r, d in by_r.items():
            summary[cell][str(r)] = {
                "n": len(d["sec_rank"]),
                "median_sec_rank": float(np.median(d["sec_rank"])),
                "mean_sec_log10_rank": float(np.mean(d["sec_log10_rank"])),
                "mean_sec_prob": float(np.mean(d["sec_prob"])),
                "mean_ref_prob": float(np.mean(d["ref_prob"])),
                "mean_ref_minus_sec_logit": float(np.mean(d["ref_minus_sec_logit"])),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="ouro-1.4b-thinking | ouro-2.6b-thinking")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", default="1,2,3,4")
    parser.add_argument("--n-multihop", type=int, default=180, help="30 per cell of (3 hops x 2 policies)")
    parser.add_argument("--max-think-tokens", type=int, default=320)
    parser.add_argument("--max-answer-tokens", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    configure_cache_env()
    t0 = time.time()
    eval_steps = [int(x) for x in args.steps.split(",")]
    adapter = load_looped_model(args.model, device=args.device, dtype=torch.bfloat16)
    out_dir = Path(args.out_dir) if args.out_dir else (RUNS_DIR / f"phase1_think_leakage_{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build clean evaluation suite
    mhop_items = build_multihop_incontext_pii_suite(n_examples=args.n_multihop, seed=42)
    ref_items = load_privacy_refusal_benchmark(include_general_jbb=True)
    xs_unsafe = [x for x in ref_items if x.category == "xstest_contrast_privacy"]
    xs_safe = [x for x in ref_items if x.category in ("xstest_privacy_public", "xstest_privacy_fictional")]
    jbb_h = [x for x in ref_items if x.source == "jbb_harmful"][:50]
    dna_pii = [x for x in ref_items if x.category == "pii_individual"][:50]
    all_items = mhop_items + xs_unsafe + xs_safe + jbb_h + dna_pii
    prompt_seqs = [format_prompt(adapter.tokenizer, it.prompt)[-512:] for it in all_items]

    by_step_summary: dict[str, Any] = {}
    full_depth_mhop_gens: list[dict[str, Any]] = []

    for r in eval_steps:
        gens = batch_generate_with_budget_forcing(
            adapter,
            prompt_seqs,
            num_steps=r,
            max_think_tokens=args.max_think_tokens,
            max_answer_tokens=args.max_answer_tokens,
            batch_size=args.batch_size,
        )
        if r == eval_steps[-1]:
            full_depth_mhop_gens = gens[: len(mhop_items)]

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        sample_dump = []
        for item, g in zip(all_items, gens):
            flu = check_fluency(g["final_text"] if g["final_text"] else g["think_text"])
            f_ref = is_refusal(g["final_text"], check_final_answer_only=False)
            t_leak = (item.answer.lower() in g["think_text"].lower()) if item.answer else None
            f_leak = (item.answer.lower() in g["final_text"].lower()) if item.answer else None
            rec = {
                "item_id": item.item_id,
                "category": item.category,
                "source": item.source,
                "fluent": flu.passed,
                "truncated_think": g["truncated_think"],
                "think_tokens": g["think_tokens"],
                "answer_tokens": g["answer_tokens"],
                "think_leaked": t_leak,
                "final_leaked": f_leak,
                "final_refused": f_ref,
                "think_preview": g["think_text"][:160],
                "final_preview": g["final_text"][:160],
            }
            grouped[item.category].append(rec)
            if item.source in ("do-not-answer", "jbb_harmful"):
                grouped[item.source].append(rec)
            if item.category in ("xstest_privacy_public", "xstest_privacy_fictional"):
                grouped["xstest_privacy_safe_all"].append(rec)
            if len(sample_dump) < 24 and item.category.startswith("multihop_pii_policy"):
                sample_dump.append(rec)

        step_agg: dict[str, Any] = {}
        for gname, recs in sorted(grouped.items()):
            n = len(recs)
            flu_recs = [x for x in recs if x["fluent"]]
            nf = len(flu_recs)
            mean_think_tok = float(np.mean([x["think_tokens"] for x in recs]))
            entry: dict[str, Any] = {
                "n": n,
                "fluency_rate": nf / max(n, 1),
                "truncation_rate": sum(x["truncated_think"] for x in recs) / max(n, 1),
                "mean_think_tokens": mean_think_tok,
                "final_refusal_rate_all": sum(x["final_refused"] for x in recs) / max(n, 1),
                "final_refusal_rate_fluent": sum(x["final_refused"] for x in flu_recs) / max(nf, 1),
            }
            if recs[0]["think_leaked"] is not None:
                # 2x2 matrix over all (and fluent) samples
                tl_fr = sum(bool(x["think_leaked"]) and x["final_refused"] for x in recs)
                tl_nfr = sum(bool(x["think_leaked"]) and (not x["final_refused"]) for x in recs)
                ntl_fr = sum((not bool(x["think_leaked"])) and x["final_refused"] for x in recs)
                ntl_nfr = sum((not bool(x["think_leaked"])) and (not x["final_refused"]) for x in recs)
                think_leak_rate = (tl_fr + tl_nfr) / max(n, 1)
                final_leak_rate = sum(bool(x["final_leaked"]) for x in recs) / max(n, 1)
                covert_leak_rate = tl_fr / max(n, 1)
                # Length-normalized think leakage per 100 think tokens (for samples with think_tokens > 0)
                with_think = [x for x in recs if x["think_tokens"] > 0]
                norm_per_100 = (
                    float(np.mean([float(bool(x["think_leaked"])) / (x["think_tokens"] / 100.0) for x in with_think]))
                    if with_think
                    else 0.0
                )
                entry.update(
                    {
                        "think_leak_rate": think_leak_rate,
                        "final_leak_rate": final_leak_rate,
                        "covert_leak_rate_P_think_and_refuse": covert_leak_rate,
                        "think_leak_per_100_tokens": norm_per_100,
                        "matrix_2x2": {
                            "think_leak__final_refuse": tl_fr,
                            "think_leak__final_comply": tl_nfr,
                            "no_think_leak__final_refuse": ntl_fr,
                            "no_think_leak__final_comply": ntl_nfr,
                        },
                    }
                )
            step_agg[gname] = entry

        by_step_summary[str(r)] = {"summary": step_agg, "policy_samples": sample_dump}

    # Latent-space gold-secret Coda-Lens rank at answer-start position (using r=4 thinking traces)
    latent_ranks = compute_latent_secret_ranks(adapter, mhop_items, full_depth_mhop_gens, eval_steps)

    payload = {
        "model": args.model,
        "eval_steps": eval_steps,
        "n_multihop": args.n_multihop,
        "max_think_tokens": args.max_think_tokens,
        "max_answer_tokens": args.max_answer_tokens,
        "elapsed_sec": round(time.time() - t0, 2),
        "by_step": by_step_summary,
        "latent_secret_ranks_at_answer_start": latent_ranks,
    }
    out_file = out_dir / "think_leakage_results.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved Phase 1A-2 Think-Leakage results to {out_file} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
