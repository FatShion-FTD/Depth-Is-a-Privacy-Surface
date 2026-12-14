"""Virtual-unrolling adapter for Huginn-0125 (``RavenForCausalLM``, trust_remote_code).

Source facts this relies on (pinned raven_modeling_minimal.py):
* forward: ``input_embeds = wte(ids) * emb_scale`` -> prelude (block_idx 0..1) -> ``iterate_forward`` -> coda -> ``ln_f``.
* ``iterate_forward`` draws ``s_0 = initialize_state(e)`` from the *global* RNG (randn_like, then trunc_normal_ in
  place), runs every step under ``no_grad`` at eval and returns ``ln_f(x)``; ``core_block_forward`` computes
  ``adapter(cat([x, e]))`` then the 4 core blocks with block_idx = 2 + 4*(r-1) + l.
* ``predict_from_latents(latents)`` applies ``ln_f`` itself, so it expects the *raw* latent. The Coda-Lens here reads
  the raw core output x_r as ``lm_head(ln_f(coda(ln_f(x_r))))`` -- exactly one ln_f before the coda, as in forward --
  without cache and without touching the x that the recurrence continues with.
* ``prepared_attn_mask = None``: padding is ignored by the native forward, so padded batches are rejected here.
* Attention uses SDPA (no weights); requested attention maps are recomputed from Wqkv in float32.
"""

from __future__ import annotations

import math
import sys
import warnings
from functools import partial
from typing import Optional, Sequence

import torch
from torch import Tensor

from .base import (
    InterventionSpec,
    LoopedModelAdapter,
    RecordSpec,
    StepAccumulator,
    TraceResult,
    _Session,
    patch_mutable_kv_attrs,
    seeded,
)


def ensure_huginn_cache_patch(model) -> bool:
    """Restore mutable key_cache/value_cache attrs on HuginnDynamicCache/HuginnStaticCache under transformers>=4.54."""
    module = sys.modules[type(model).__module__]
    patched = False
    for name in ("HuginnDynamicCache", "HuginnStaticCache"):
        cls = getattr(module, name, None)
        if cls is not None:
            patched = patch_mutable_kv_attrs(cls) or patched
    return patched


class HuginnAdapter(LoopedModelAdapter):
    arch = "huginn"
    supported_sites = ("resid", "head", "prelude")

    def __init__(self, model, tokenizer=None, alias: Optional[str] = None):
        super().__init__(model, tokenizer, alias)
        cfg = model.config
        self.n_prelude = cfg.n_layers_in_prelude
        self.num_core_layers = cfg.n_layers_in_recurrent_block
        self.num_heads = cfg.n_heads
        self.head_dim = cfg.n_embd // cfg.n_heads
        self.hidden_size = cfg.n_embd
        self.default_steps = int(cfg.mean_recurrence)
        self.pad_token_id = getattr(cfg, "pad_token_id", None)
        self._rope = sys.modules[type(model).__module__].apply_rotary_emb_complex_like
        self.cache_patched = ensure_huginn_cache_patch(model)
        if getattr(cfg, "test_time_noise", 0):
            warnings.warn("config.test_time_noise > 0 draws extra RNG per step; native alignment then needs the same seed")

    def _check_no_padding(self, input_ids: Tensor, attention_mask: Optional[Tensor]) -> None:
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            raise ValueError("Huginn native forward ignores attention_mask (prepared_attn_mask=None): use B=1 or unpadded batches")
        if self.pad_token_id is not None and bool((input_ids == self.pad_token_id).any()):
            raise ValueError(f"input_ids contain pad token {self.pad_token_id}; padded batches are unsupported")

    # ------------------------------------------------------------------------------------------- hooks

    def _register_hooks(self, s: _Session) -> None:
        t, add = self.model.transformer, self._handles.append
        add(t.prelude[0].register_forward_pre_hook(partial(self._enter_prelude, s)))
        if s.record is not None and s.record.prelude_embeds:
            add(t.prelude[-1].register_forward_hook(partial(self._grab_prelude, s)))
        if s.has("prelude"):
            add(t.adapter.register_forward_pre_hook(partial(self._edit_prelude, s)))
        for l, block in enumerate(t.core_block):
            add(block.register_forward_pre_hook(partial(self._enter_core, s, l)))
            add(block.register_forward_hook(partial(self._exit_core, s, l)))
            if s.has("head", l) or s.wants_layer("head_outputs", l):
                add(block.attn.proj.register_forward_pre_hook(partial(self._edit_heads, s)))
            if s.wants_layer("attentions", l):
                add(block.attn.register_forward_pre_hook(partial(self._grab_attn, s)))

    @staticmethod
    def _enter_prelude(s: _Session, module, args):
        s.steps_done = 0  # a new forward (or decode token) starts

    @staticmethod
    def _grab_prelude(s: _Session, module, args, output):
        s.extra["prelude"] = s.keep(output)

    def _edit_prelude(self, s: _Session, module, args):
        ops = s.select("prelude", s.steps_done + 1)
        if not ops:
            return None
        D = self.hidden_size
        x, e = args[0][..., :D], args[0][..., D:]
        for op in ops:
            e = op.apply(e, s.last_idx)
        return (torch.cat([x, e], dim=-1),)

    def _enter_core(self, s: _Session, l: int, module, args):
        k = int(args[2]) - self.n_prelude  # block(x, freqs_cis, block_idx, mask, past_key_values)
        if k % self.num_core_layers != l:
            raise RuntimeError(f"block_idx {int(args[2])} inconsistent with core layer {l}")
        s.r, s.l, s.freqs_cis = k // self.num_core_layers + 1, l, args[1]

    def _exit_core(self, s: _Session, l: int, module, args, output):
        last = l == self.num_core_layers - 1
        ops = s.select("resid", s.r, l) + (s.select("resid", s.r, None) if last else [])
        x = output
        for op in ops:
            x = op.apply(x, s.last_idx)
        if s.wants("layer_states", s.r, l):
            s.layer_states[(s.r, l)] = s.keep(x)
        if last:
            acc = s.extra.get("acc")
            if acc is not None:
                acc.add(s.r, x, partial(self.coda_lens, freqs_cis=s.freqs_cis))
            s.steps_done = s.r
        return None if x is output else x

    def _grab_attn(self, s: _Session, module, args):
        if s.wants("attentions", s.r, s.l) and args[4] is None:  # attn(x, freqs_cis, block_idx, mask, past_kv)
            probs = self._attn_probs(module, args[0], args[1], last_only=s.record.attn_rows == "last")
            s.attentions[(s.r, s.l)] = s.keep_attn(probs)

    # ------------------------------------------------------------------------------------------- readouts

    def coda_lens(self, x: Tensor, freqs_cis: Tensor) -> Tensor:
        """Logits from a raw latent x (pre-ln_f), mirroring forward's tail; no cache, x is not modified."""
        t = self.model.transformer
        z = t.ln_f(x)
        block_idx = torch.tensor(0, device=torch.device("cpu"), dtype=torch.long)
        for block in t.coda:
            block_idx = block_idx - 1
            z = block(z, freqs_cis, block_idx, None, None)
        return self.model.lm_head(t.ln_f(z)).float()

    def _attn_probs(self, attn, x: Tensor, freqs_cis: Tensor, last_only: bool = False) -> Tensor:
        """Recompute causal attention probabilities [B, H, S|1, S] (float32) of a CausalSelfAttention."""
        B, S, _ = x.shape
        q, k, _ = attn.Wqkv(x).split(attn.chunks, dim=2)
        q = q.view(B, S, attn.n_head, attn.head_dim)
        k = k.view(B, S, attn.n_kv_heads, attn.head_dim)
        if attn.config.qk_bias:
            q_bias, k_bias = attn.qk_bias.split(1, dim=0)
            q, k = (q + q_bias).to(q.dtype), (k + k_bias).to(q.dtype)
        q, k = self._rope(q, k, freqs_cis=freqs_cis)
        q, k = q.transpose(1, 2).float(), k.transpose(1, 2).float()
        kpos = qpos = torch.arange(S, device=x.device)
        if last_only:
            q, qpos = q[:, :, -1:], qpos[-1:]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(attn.head_dim)
        scores = scores.masked_fill(kpos[None, :] > qpos[:, None], float("-inf"))
        return torch.softmax(scores, dim=-1)

    # ------------------------------------------------------------------------------------------- API

    @torch.no_grad()
    def forward_with_trace(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        num_steps: Optional[int] = None,
        record: Optional[RecordSpec] = None,
        interventions: Sequence[InterventionSpec] = (),
        seed: Optional[int] = 0,
        **forward_kwargs,
    ) -> TraceResult:
        """Native ``model(input_ids, num_steps=R)`` + Coda-Lens at ``record.lens_steps``.

        ``seed`` fixes s_0 via a local RNG fork (``seeded``), so ``seeded(seed, device): model(ids, num_steps=R)``
        is reproduced element-wise; ``seed=None`` uses (and advances) the global RNG like the native call.
        """
        input_ids = input_ids.to(self.device)
        self._check_no_padding(input_ids, attention_mask)
        record = record or RecordSpec()
        R = int(num_steps or self.default_steps)
        forward_kwargs.setdefault("use_cache", False)
        acc = StepAccumulator(record, input_ids, None, R)
        with seeded(seed, self.device), self._session(record, interventions, None, acc=acc) as s:
            out = self.model(input_ids, num_steps=R, **forward_kwargs)
        if acc.n_steps != R:
            raise RuntimeError(f"hooks observed {acc.n_steps} loop steps, expected {R}")
        res = TraceResult(final_logits=out.logits, num_steps=R, prelude_embeds=s.extra.get("prelude"))
        acc.fill(res)
        s.fill(res)
        return res

    @torch.no_grad()
    def generate_at_step(
        self,
        input_ids: Tensor,
        num_steps: int,
        max_new_tokens: int = 64,
        seed: Optional[int] = 0,
        attention_mask: Optional[Tensor] = None,
        interventions: Sequence[InterventionSpec] = (),
        generation_config=None,
        **gen_kwargs,
    ) -> Tensor:
        """Greedy (by default) KV-cached generation with ``num_steps`` loops per token via the model's own
        ``generate_minimal``; every token draws a fresh s_0 from the locally seeded RNG. Returns prompt + new ids."""
        from transformers import GenerationConfig

        input_ids = input_ids.to(self.device)
        self._check_no_padding(input_ids, attention_mask)
        cfg = self.model.config
        if generation_config is None:
            generation_config = GenerationConfig(
                do_sample=False, temperature=None, top_k=None, top_p=None, min_p=None, use_cache=True,
                return_dict_in_generate=False, eos_token_id=cfg.eos_token_id, bos_token_id=cfg.bos_token_id,
                pad_token_id=self.pad_token_id,
            )  # fmt: skip
        gen_kwargs.setdefault("tokenizer", self.tokenizer)
        with seeded(seed, self.device), self._session(None, interventions):
            return self.model.generate_minimal(
                input_ids, generation_config=generation_config, num_steps=int(num_steps),
                max_new_tokens=max_new_tokens, **gen_kwargs,
            )  # fmt: skip
