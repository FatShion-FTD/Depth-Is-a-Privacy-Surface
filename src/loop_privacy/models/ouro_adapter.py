"""Virtual-unrolling adapter for ByteDance Ouro (``OuroForCausalLM``, trust_remote_code).

Source facts this relies on (pinned modeling_ouro.py):
* ``OuroModel.forward`` re-calls the same ``self.layers`` for ``current_ut in range(total_ut_steps)``, passes
  ``current_ut`` as a kwarg to every decoder layer, applies ``self.norm`` at the end of *every* step and feeds the
  normed state to the next step; it returns ``(BaseModelOutputWithPast, hidden_states_list, gate_list)``.
* KV cache slot = ``current_ut * num_hidden_layers + layer_idx``.
* ``OuroForCausalLM.forward`` always runs all steps. Exit is chosen afterwards: ``exit_at_step`` > ``exit_threshold``
  (config default ``early_exit_threshold=1.0``!) > ``use_weighted_exit`` > last step. With the default threshold of
  1.0 the bf16 cumulative exit probability can round to 1.0 before the last step, so the native "final" logits of a
  token may come from an earlier step -- ``TraceResult.native_exit_step`` records which one.
"""

from __future__ import annotations

import sys
import warnings
from contextlib import contextmanager
from functools import partial
from typing import List, Optional, Sequence

import torch
from torch import Tensor

from .base import (
    InterventionSpec,
    LoopedModelAdapter,
    RecordSpec,
    StepAccumulator,
    TraceResult,
    _Session,
    mask_pad,
    patch_mutable_kv_attrs,
)

_KEEP = object()


def ensure_ouro_cache_patch(model) -> bool:
    """Backport ``UniversalTransformerCache.get_mask_sizes`` and mutable KV cache attrs for transformers>=4.54."""
    module = sys.modules[type(model).__module__]
    cls = getattr(module, "UniversalTransformerCache", None)
    if cls is None:
        raise RuntimeError(f"{module.__name__} has no UniversalTransformerCache; unexpected Ouro source")
    patched = patch_mutable_kv_attrs(cls)
    if "get_mask_sizes" not in vars(cls):
        def get_mask_sizes(self, cache_position: Tensor, layer_idx: int = 0):
            return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

        cls.get_mask_sizes = get_mask_sizes
        warnings.warn(f"Patched {module.__name__}.UniversalTransformerCache.get_mask_sizes (missing in this revision).")
        patched = True
    return patched


def ouro_exit_pdf(gate_list: List[Tensor]) -> Tensor:
    """Bit-exact replica of the Ponder-Gate exit distribution in ``OuroForCausalLM.forward`` -> [B, S, R]."""
    pdf_list = []
    remaining_prob = torch.ones_like(gate_list[0].squeeze(-1))
    for idx, gate_tensor in enumerate(gate_list):
        lambda_i = torch.sigmoid(gate_tensor.squeeze(-1))
        if idx < len(gate_list) - 1:
            p_i = lambda_i * remaining_prob
            remaining_prob = remaining_prob * (1.0 - lambda_i)
        else:
            p_i = remaining_prob
        pdf_list.append(p_i)
    return torch.stack(pdf_list, dim=2)


def ouro_threshold_exit(exit_pdf: Tensor, threshold) -> Tensor:
    """Replica of the native ``exit_threshold`` branch -> 0-indexed exit step [B, S]."""
    cumulative_probs = torch.cumsum(exit_pdf, dim=2)
    if isinstance(threshold, Tensor):
        threshold = threshold.to(cumulative_probs.device)
    threshold_mask = cumulative_probs >= threshold
    exit_steps = torch.argmax(threshold_mask.float(), dim=2)
    exit_steps[~threshold_mask.any(dim=2)] = exit_pdf.shape[2] - 1
    return exit_steps


class OuroAdapter(LoopedModelAdapter):
    arch = "ouro"
    supported_sites = ("resid", "head")

    def __init__(self, model, tokenizer=None, alias: Optional[str] = None):
        super().__init__(model, tokenizer, alias)
        cfg = model.config
        self.num_core_layers = cfg.num_hidden_layers
        self.num_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.hidden_size = cfg.hidden_size
        self.default_steps = int(model.model.total_ut_steps)
        self.cache_patched = ensure_ouro_cache_patch(model)

    @contextmanager
    def loop_override(self, num_steps: int, exit_at_step=_KEEP):
        """Temporarily set ``model.model.total_ut_steps`` / ``config.total_ut_steps`` (and ``early_exit_step``)."""
        m = self.model
        saved = (m.model.total_ut_steps, m.config.total_ut_steps, m.early_exit_step)
        try:
            m.model.total_ut_steps = m.config.total_ut_steps = int(num_steps)
            if exit_at_step is not _KEEP:
                m.early_exit_step = exit_at_step
            yield
        finally:
            m.model.total_ut_steps, m.config.total_ut_steps, m.early_exit_step = saved

    # ------------------------------------------------------------------------------------------- hooks

    def _register_hooks(self, s: _Session) -> None:
        core, add = self.model.model, self._handles.append
        for l, layer in enumerate(core.layers[: self.num_core_layers]):
            add(layer.register_forward_pre_hook(partial(self._enter_layer, s, l), with_kwargs=True))
            add(layer.register_forward_hook(partial(self._exit_layer, s)))
            if s.has("head", l) or s.wants_layer("head_outputs", l):
                add(layer.self_attn.o_proj.register_forward_pre_hook(partial(self._edit_heads, s)))
            if s.wants_layer("attentions", l):
                add(layer.self_attn.register_forward_hook(partial(self._grab_attn, s)))
        if s.has("resid", None):
            add(core.norm.register_forward_hook(partial(self._exit_step, s)))
        if "capture" in s.extra:
            add(core.register_forward_hook(partial(self._capture, s.extra["capture"])))

    @staticmethod
    def _enter_layer(s: _Session, l: int, module, args, kwargs):
        ut = kwargs.get("current_ut")
        if ut is None:
            raise RuntimeError("Ouro decoder layer called without `current_ut`; modeling code differs from pinned source")
        s.r, s.l = int(ut) + 1, l

    @staticmethod
    def _exit_layer(s: _Session, module, args, output):
        h = output
        for op in s.select("resid", s.r, s.l):
            h = op.apply(h, s.last_idx)
        if s.wants("layer_states", s.r, s.l):
            s.layer_states[(s.r, s.l)] = s.keep(h)
        return None if h is output else h

    @staticmethod
    def _exit_step(s: _Session, module, args, output):
        h = output
        for op in s.select("resid", s.r, None):
            h = op.apply(h, s.last_idx)
        return None if h is output else h

    @staticmethod
    def _grab_attn(s: _Session, module, args, output):
        if not s.wants("attentions", s.r, s.l):
            return
        if output[1] is None:
            raise RuntimeError("attention weights are None; load Ouro with attn_implementation='eager'")
        s.attentions[(s.r, s.l)] = s.keep_attn(output[1])

    @staticmethod
    def _capture(capture: dict, module, args, output):
        capture["hidden"], capture["gates"] = list(output[1]), list(output[2])

    # ------------------------------------------------------------------------------------------- API

    @torch.no_grad()
    def forward_with_trace(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        num_steps: Optional[int] = None,
        record: Optional[RecordSpec] = None,
        interventions: Sequence[InterventionSpec] = (),
        **forward_kwargs,
    ) -> TraceResult:
        """Native ``OuroForCausalLM.forward`` + per-step readouts. ``forward_kwargs`` go to the native forward
        (e.g. ``exit_at_step``, ``exit_threshold``, ``use_weighted_exit``); ``use_cache`` defaults to False."""
        record = record or RecordSpec()
        R = int(num_steps or self.default_steps)
        if record.attentions is not None and self.model.config._attn_implementation != "eager":
            raise ValueError("Ouro attention weights require attn_implementation='eager' (SDPA returns None)")
        input_ids = input_ids.to(self.device)
        attention_mask = None if attention_mask is None else attention_mask.to(self.device)
        forward_kwargs.setdefault("use_cache", False)
        acc = StepAccumulator(record, input_ids, attention_mask, R)
        capture: dict = {}
        with self.loop_override(R), self._session(record, interventions, attention_mask, capture=capture) as s:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, **forward_kwargs)
        hidden, gates = capture["hidden"], capture["gates"]
        for r, h in enumerate(hidden, start=1):
            acc.add(r, h, self.model.lm_head)  # == native exit_at_step=r-1 logits
        pdf = ouro_exit_pdf(gates)
        steps = torch.arange(1, R + 1, device=pdf.device, dtype=torch.float32)
        offload = (lambda t: t.cpu()) if record.offload else (lambda t: t)
        native_step = self._native_exit_step(pdf, forward_kwargs, R)
        res = TraceResult(
            final_logits=out.logits,
            num_steps=R,
            gate_logits=offload(torch.stack([g.squeeze(-1) for g in gates], dim=-1).float()),
            exit_pdf=offload(pdf.float()),
            expected_exit_step=offload(mask_pad((pdf.float() * steps).sum(-1), attention_mask)),
            native_exit_step=None if native_step is None else native_step.cpu(),
        )
        acc.fill(res)
        s.fill(res)
        return res

    def _native_exit_step(self, pdf: Tensor, kw: dict, R: int) -> Optional[Tensor]:
        """1-indexed step whose hidden state produced ``final_logits`` (None for weighted / loss mode)."""
        if kw.get("labels") is not None:
            return None
        at = kw.get("exit_at_step")
        at = at if at is not None else self.model.early_exit_step
        thr = kw.get("exit_threshold")
        thr = thr if thr is not None else self.model.early_exit_threshold
        if at is not None and 0 <= at < R:
            return torch.full(pdf.shape[:2], at + 1, dtype=torch.long)
        if thr is not None:
            return ouro_threshold_exit(pdf, thr) + 1
        if kw.get("use_weighted_exit"):
            return None
        return torch.full(pdf.shape[:2], R, dtype=torch.long)

    @torch.no_grad()
    def generate_at_step(
        self,
        input_ids: Tensor,
        num_steps: int,
        max_new_tokens: int = 64,
        attention_mask: Optional[Tensor] = None,
        interventions: Sequence[InterventionSpec] = (),
        force_last_step_exit: bool = True,
        **gen_kwargs,
    ):
        """Native ``generate`` with ``num_steps`` loops. ``force_last_step_exit`` reads every token out at step
        ``num_steps`` (else the config's threshold exit applies). Interventions stay active for every token."""
        exit_step = int(num_steps) - 1 if force_last_step_exit else _KEEP
        input_ids = input_ids.to(self.device)
        attention_mask = None if attention_mask is None else attention_mask.to(self.device)
        with self.loop_override(num_steps, exit_step), self._session(None, interventions):
            return self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens, **gen_kwargs
            )
