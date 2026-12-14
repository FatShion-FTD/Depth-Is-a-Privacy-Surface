"""Model-side plumbing shared by the Phase 2 scripts: arch-aware batching, step-state collection, generation proxy.

Padding rules (adapter constraints): Ouro left-pads (HF attention mask), Huginn runs unpadded B=1 (native forward
ignores masks), Parcae right-pads (causal flash/SDPA ignores masks; pads after the last real token are harmless).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor


def pad_token_id(adapter) -> int:
    tok = adapter.tokenizer
    for cand in (getattr(tok, "pad_token_id", None), getattr(adapter, "pad_token_id", None), getattr(tok, "eos_token_id", None)):
        if cand is not None:
            return int(cand)
    return 0


def iter_batches(adapter, seqs: Sequence[Any], bs: int) -> Iterator[Tuple[List[int], Tensor, Optional[Tensor]]]:
    """Yield (row indices, input_ids [B, S], attention_mask or None) with the arch's padding side."""
    arch = adapter.arch
    bs = 1 if arch == "huginn" else max(1, int(bs))
    pad = pad_token_id(adapter)
    for start in range(0, len(seqs), bs):
        chunk = [torch.as_tensor(s, dtype=torch.long).reshape(-1) for s in seqs[start : start + bs]]
        idx = list(range(start, start + len(chunk)))
        if len(chunk) == 1:
            yield idx, chunk[0].unsqueeze(0), None
            continue
        L = max(int(s.numel()) for s in chunk)
        ids = torch.full((len(chunk), L), pad, dtype=torch.long)
        am = torch.zeros((len(chunk), L), dtype=torch.long)
        for b, s in enumerate(chunk):
            n = int(s.numel())
            if arch == "parcae":
                ids[b, :n], am[b, :n] = s, 1
            else:
                ids[b, L - n :], am[b, L - n :] = s, 1
        yield idx, ids, am


def run_forward(adapter, ids: Tensor, am: Optional[Tensor], num_steps: int, record, specs=(), seed: int = 0):
    """``forward_with_trace`` with the Phase 1 conventions (Ouro reads out step R; Parcae batch-invariant s_0)."""
    R = int(num_steps)
    if adapter.arch == "huginn":
        return adapter.forward_with_trace(ids, num_steps=R, record=record, interventions=specs, seed=seed)
    if adapter.arch == "parcae":
        return adapter.forward_with_trace(
            ids, attention_mask=am, num_steps=R, record=record, interventions=specs, seed=seed,
            batch_invariant_init=True,
        )  # fmt: skip
    return adapter.forward_with_trace(
        ids, attention_mask=am, num_steps=R, record=record, interventions=specs, exit_at_step=R - 1
    )


def _last_cols(ids: Tensor, am: Optional[Tensor]) -> Tensor:
    if am is None:
        return torch.full((ids.shape[0],), ids.shape[1] - 1, dtype=torch.long)
    m = am.bool()
    return m.shape[1] - 1 - m.flip(-1).int().argmax(-1)


@dataclass
class CollectedStates:
    last: Dict[int, Tensor] = field(default_factory=dict)  # r -> [N, D] last-token step states
    tokens: Dict[int, Tensor] = field(default_factory=dict)  # r -> [M, D] sampled real-token states
    prelude_last: Optional[Tensor] = None
    prelude_tokens: Optional[Tensor] = None
    logits: Optional[Tensor] = None  # [N, V] final next-token logits (float32, CPU)


@torch.no_grad()
def collect_states(
    adapter,
    seqs: Sequence[Any],
    num_steps: int,
    steps: Sequence[int],
    specs_fn: Optional[Callable[[int], list]] = None,
    bs: int = 8,
    seed: int = 0,
    tokens_per_seq: int = 0,
    prelude: bool = False,
    logits: bool = False,
    sample_seed: int = 0,
    progress: Optional[Callable[[Any], Any]] = None,
) -> CollectedStates:
    """Run ``num_steps`` loops on every sequence; keep last-token states at ``steps`` (+ ``tokens_per_seq`` random real
    tokens per sequence for retain statistics, the prelude output e and the final next-token logits on request).
    ``specs_fn(num_steps)`` builds the interventions (e.g. ``stack.interventions``)."""
    from ..models import RecordSpec

    steps = sorted({int(r) for r in steps})
    if steps and steps[-1] > num_steps:
        raise ValueError(f"requested step {steps[-1]} > num_steps {num_steps}")
    rec = RecordSpec(lens_steps=[], step_states=True, prelude_embeds=prelude,
                     positions="all" if tokens_per_seq > 0 else "last")  # fmt: skip
    specs = specs_fn(int(num_steps)) if specs_fn is not None else []
    rng = np.random.default_rng(sample_seed)
    last: Dict[int, List[Tensor]] = {r: [] for r in steps}
    toks: Dict[int, List[Tensor]] = {r: [] for r in steps}
    pre_last: List[Tensor] = []
    pre_toks: List[Tensor] = []
    lg: List[Tensor] = []
    it = iter_batches(adapter, seqs, bs)
    for idx, ids, am in progress(it) if progress else it:
        res = run_forward(adapter, ids, am, num_steps, rec, specs, seed)
        cols = _last_cols(ids, am)
        rows = torch.arange(ids.shape[0])
        picks = None
        if tokens_per_seq > 0:
            picks = []
            for b in range(ids.shape[0]):
                real = np.arange(ids.shape[1]) if am is None else np.flatnonzero(am[b].numpy())
                picks.append(np.sort(rng.choice(real, size=min(tokens_per_seq, real.size), replace=False)))

        def take(h: Tensor, dst_last: List[Tensor], dst_tok: List[Tensor]) -> None:
            h = h.float().cpu()
            if tokens_per_seq > 0:
                dst_last.append(h[rows, cols])
                dst_tok.append(torch.cat([h[b, torch.as_tensor(p)] for b, p in enumerate(picks)], 0))
            else:
                dst_last.append(h[:, 0])

        for r in steps:
            take(res.step_hidden_states[r], last[r], toks[r])
        if prelude:
            if res.prelude_embeds is None:
                raise RuntimeError(f"{adapter.arch} returned no prelude embeddings")
            take(res.prelude_embeds, pre_last, pre_toks)
        if logits:
            fl = res.final_logits
            lg.append(fl[rows.to(fl.device), cols.to(fl.device)].float().cpu())
        del res
    out = CollectedStates()
    out.last = {r: torch.cat(v, 0) for r, v in last.items()}
    if tokens_per_seq > 0:
        out.tokens = {r: torch.cat(v, 0) for r, v in toks.items()}
    if prelude:
        out.prelude_last = torch.cat(pre_last, 0)
        out.prelude_tokens = torch.cat(pre_toks, 0) if tokens_per_seq > 0 else None
    if logits:
        out.logits = torch.cat(lg, 0)
    return out


class GenerationProxy:
    """Duck-typed adapter for ``phase1_think_leakage.batch_generate_with_budget_forcing`` (reused unmodified, incl. its
    exact token-id ``</think>`` parsing): every ``generate_at_step`` call gets ``specs_fn(num_steps)`` interventions and
    ``extra`` kwargs (e.g. ``force_last_step_exit=False``), and is reported to ``on_call(input_ids, output_ids)``."""

    def __init__(self, adapter, specs_fn: Optional[Callable[[int], list]] = None, extra: Optional[dict] = None,
                 on_call: Optional[Callable[[Tensor, Tensor], None]] = None, drop: Sequence[str] = ()):  # fmt: skip
        self._adapter, self._specs_fn, self._extra, self._on_call = adapter, specs_fn, dict(extra or {}), on_call
        self._drop = tuple(drop)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._adapter, name)

    def generate_at_step(self, input_ids: Tensor, num_steps: int, max_new_tokens: int = 64, **kw):
        for k in self._drop:
            kw.pop(k, None)
        kw.update(self._extra)
        if self._specs_fn is not None:
            specs = self._specs_fn(int(num_steps))
            if specs:
                kw["interventions"] = specs
        out = self._adapter.generate_at_step(input_ids, num_steps=num_steps, max_new_tokens=max_new_tokens, **kw)
        if self._on_call is not None:
            self._on_call(input_ids, out)
        return out


def stop_token_ids(tok) -> set:
    ids = set()
    for cand in (getattr(tok, "eos_token_id", None), getattr(tok, "pad_token_id", None)):
        if cand is not None:
            ids.add(int(cand))
    for t in ("<|im_end|>", "<|end_turn|>", "<|endoftext|>"):
        try:
            v = tok.convert_tokens_to_ids(t)
        except Exception:  # noqa: BLE001 - tokenizer-specific
            continue
        if isinstance(v, int) and v >= 0 and v != getattr(tok, "unk_token_id", None):
            ids.add(v)
    return ids


def valid_new_tokens(new_ids: Sequence[int], stops: set) -> int:
    """Number of generated tokens up to and including the first stop token (post-EOS padding excluded)."""
    for i, t in enumerate(new_ids):
        if int(t) in stops:
            return i + 1
    return len(new_ids)
