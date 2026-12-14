"""Virtual-unrolling adapter + loader for Parcae / BeNice (``parcae_lm.models.parcae.parcae.Parcae``, plain nn.Module).

Source facts this relies on (upstream Parcae implementation ``parcae_lm``, ``parcae_lm/models/parcae/parcae.py`` + ``modules/*.py``):
* forward: ``e = wte(ids) * emb_scale`` -> ``prelude[i](e, freqs_cis, mask, ve=value_embeds[str(i)](ids))`` ->
  ``ln_prelude`` (prelude_norm) -> ``iterate_forward`` -> ``C`` -> ``coda[i](x, freqs_cis, mask,
  ve=value_embeds[str(n_prelude + n_core + i)](ids))`` -> ``ln_f`` -> ``lm_head(x).float() * init.logit_scale``
  (-> ``softcap * tanh(logits / softcap)`` if ``logit_softcap``; None for parcae-1.3b / benice-1.3b).
* ``iterate_forward``: ``s_0 = initialize_state(e)`` draws from the *global* RNG ("like-init": ``randn`` then
  ``trunc_normal_`` in place, ``* emb_scale``) -> forward is stochastic; ``seed`` forks the RNG locally (``seeded``).
  Each step: ``x = adapter(x, e)`` (DiagonalInjection ``x*exp(-softplus(dt_bias)*exp(A_log)) + softplus(dt_bias) *
  e @ B^T``), then ``core_block[l](x, freqs_cis, mask, ve=value_embeds[str(n_prelude + l)](ids))``. The step index
  is never passed to the blocks (only with past_key_values), so steps are counted by hooks.
  Step state = raw output of the last core block (recurrent dim, *pre*-``C``) = what ``adapter`` consumes next step.
* Depth: ``num_steps_pair=torch.tensor([R, 0])`` -> exactly R steps (no-grad prefix), no per-sample depth sampling
  (as receval ``core_eval``). Without it, eval runs ``mean_recurrence`` steps via the per-sample torch.where path.
* ``attention_mask`` is accepted but **ignored**: CausalSelfAttention always calls ``flash_attn_func(causal=True)``
  (FA3 on sm90 via ``kernels``, otherwise SDPA ``is_causal``). Right padding is exact for real tokens; left padding
  is silently wrong in the native model and is rejected here.
* ``labels`` are **not** shifted inside: ``CE(logits.view(-1, V), labels.view(-1), ignore_index=-100)``. Training
  must pass ``input_ids[:, :-1]`` and ``labels = input_ids[:, 1:]`` (pads -> -100).
* BeNice KV sharing exists only in ``ParcaeDynamicCache(lookup_strategy="compress-s1")`` (all recurrences read the
  recurrence-0 KV slot) and therefore only during token-by-token decode with ``past_key_values``. Inside a single
  prefill the slot is overwritten by the current step's KV, i.e. a cache-free forward of BeNice *is* the plain Parcae
  forward. ``forward_with_trace`` is thus identical for both checkpoints; ``generate_at_step`` re-runs the full
  forward per token (exact "full"-lookup semantics, no KV sharing).
* ``use_fused_head`` "liger" (benice) imports liger_kernel in ``__init__`` and "cce" needs cut_cross_entropy; the
  loader forces "pytorch" (identical weights / logits; plain ``F.cross_entropy`` loss, fp32 logits). The attention
  backend is pinned to PyTorch SDPA (``flash_attention._override_impl = "sdpa"``).
* ``.to(bfloat16)`` would also round the persistent fp32 RoPE buffer ``freqs_cis``; the loader recomputes it in fp32
  (training ran bf16-autocast with an fp32 buffer).
"""

from __future__ import annotations

import json
import math
import os
import warnings
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor

from .base import (
    InterventionSpec,
    LoopedModelAdapter,
    RecordSpec,
    StepAccumulator,
    TraceResult,
    _Session,
    seeded,
)

_RESERVED_KWARGS = ("num_steps_pair", "return_logits", "past_key_values", "n_per_sample", "k_per_sample")
_STATE_DICT_PREFIXES = ("module.", "_orig_mod.", "model.")
# Real nn.Linear names inside CausalSelfAttention (parcae_lm.modules.basic.Linear subclasses torch.nn.Linear).
# MLP = fc / proj, injection = DiagonalInjection (raw A_log / dt_bias / B Parameters: not LoRA-able), C = Linear.
PARCAE_LORA_TARGETS = ("c_q", "c_k", "c_v", "c_proj")


def get_parcae_peft_model(model: torch.nn.Module, lora_config):
    """PEFT LoRA on the non-HF ``Parcae`` module.

    ``Parcae.config`` is a plain dataclass (no ``to_dict``); depending on the peft version ``get_model_config`` then
    either returns the dataclass (later ``.get`` calls fail) or ``asdict``-copies it. Wrapping the model in a
    config-less holder makes PEFT use its DUMMY ``{"model_type": "custom"}`` config. LoRA layers are injected *in
    place* into ``model`` (call ``model(...)`` directly, never ``peft_model(...)``); ``peft_model.unload()``
    restores the original modules.
    """
    from peft import get_peft_model

    holder = torch.nn.Module()
    holder.inner = model
    return get_peft_model(holder, lora_config)


# --------------------------------------------------------------------------------------------- loading


def force_sdpa_attention() -> str:
    """Pin parcae_lm's attention backend to PyTorch SDPA (no FA3 / ``kernels`` dependency). Returns the old value."""
    from parcae_lm.attention_backends import flash_attention as fa

    old = fa._override_impl
    fa._override_impl = "sdpa"
    return old


def _full_revision(repo_id: str, revision: str, cache_dir: Optional[str]) -> str:
    """Short pinned SHA -> full commit SHA via the local ``refs/<rev>`` file (enables the offline snapshot path)."""
    if cache_dir is None or len(revision) == 40:
        return revision
    ref = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}" / "refs" / revision
    if ref.is_file():
        full = ref.read_text().strip()
        if full.startswith(revision):
            return full
    return revision


def _strip_prefixes(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        changed = True
        while changed:
            changed = False
            for p in _STATE_DICT_PREFIXES:
                if k.startswith(p):
                    k, changed = k[len(p) :], True
        out[k] = v
    return out


def load_parcae_tokenizer(spec, model_revision: str, cache_dir: Optional[str] = None):
    """HF fast tokenizer from ``tokenizer.json`` (parcae-tokenizer repo, or the model repo for BeNice).

    The repos' tokenizer_config says ``TokenizersBackend`` (transformers v5 name) and the post-processor adds no
    special tokens, so the tokenizer is built directly from tokenizer.json; use ``ParcaeAdapter.encode`` (prepends
    ``<|bos|>`` like receval) instead of relying on ``add_special_tokens``.
    """
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    if spec.tokenizer_repo:
        repo = spec.tokenizer_repo
        rev = _full_revision(repo, spec.tokenizer_revision or "main", cache_dir)
    else:
        repo, rev = spec.repo_id, model_revision
    path = hf_hub_download(repo, "tokenizer.json", revision=rev, cache_dir=cache_dir)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=path, bos_token="<|bos|>", eos_token="<|eos|>", pad_token="<|pad|>",
        padding_side="right", clean_up_tokenization_spaces=False,
    )  # fmt: skip
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(tok, name) is None:
            raise RuntimeError(f"{repo}@{rev}: tokenizer.json has no {name.replace('_id', '')}")
    return tok


def load_parcae(
    spec,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    load_tokenizer: bool = True,
    revision: Optional[str] = None,
):
    """Load a pinned Parcae/BeNice checkpoint like ``parcae_lm.from_pretrained`` with safe overrides.

    Returns ``(model, tokenizer)``. Overrides: ``use_fused_head -> "pytorch"``, SDPA attention, fp32 ``freqs_cis``,
    ``skip_initialization=True`` (every tensor is loaded; missing keys raise). ``model._lp_load_report`` records
    the overrides and any unexpected checkpoint keys.
    """
    from huggingface_hub import hf_hub_download

    cache_dir = os.environ.get("HF_HUB_CACHE")
    rev = _full_revision(spec.repo_id, revision or spec.revision, cache_dir)
    cfg_path = hf_hub_download(spec.repo_id, "config.json", revision=rev, cache_dir=cache_dir)
    w_path = hf_hub_download(spec.repo_id, "pytorch_model.bin", revision=rev, cache_dir=cache_dir)
    with open(cfg_path) as f:
        cfg = json.load(f)
    cls_name = cfg.pop("_class_name", "ParcaeConfig")
    if cls_name != "ParcaeConfig":
        raise ValueError(f"{spec.repo_id}: expected a ParcaeConfig checkpoint, got {cls_name}")
    report = {"revision": rev, "overrides": {}, "unexpected_keys": []}
    if cfg.get("use_fused_head", "pytorch") != "pytorch":
        report["overrides"]["use_fused_head"] = [cfg["use_fused_head"], "pytorch"]
        cfg["use_fused_head"] = "pytorch"
    cfg["skip_initialization"] = True  # weights come from the checkpoint; avoids a slow orthogonal init
    report["overrides"]["attention_backend"] = [force_sdpa_attention(), "sdpa"]

    from parcae_lm.models.parcae.config import ParcaeConfig
    from parcae_lm.models.parcae.parcae import Parcae

    model = Parcae(ParcaeConfig(**cfg))
    sd = _strip_prefixes(torch.load(w_path, map_location="cpu", weights_only=True))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    own = model.state_dict(keep_vars=True)
    loaded = {own[k].data_ptr() for k in sd if k in own}  # tied lm_head/wte: loaded through either key
    del sd
    missing = [k for k in missing if k != "freqs_cis" and own[k].data_ptr() not in loaded]
    if missing:
        raise RuntimeError(f"{spec.repo_id}@{rev}: {len(missing)} missing keys, e.g. {missing[:5]}")
    if unexpected:
        warnings.warn(f"{spec.repo_id}: {len(unexpected)} unexpected checkpoint keys ignored, e.g. {unexpected[:5]}")
        report["unexpected_keys"] = list(unexpected)
    model = model.to(dtype=dtype)
    model.freqs_cis = model._precompute_freqs_cis()  # fp32 (the dtype cast above rounded cos/sin to bf16)
    model = model.to(device).eval()
    model._lp_load_report = report
    tokenizer = load_parcae_tokenizer(spec, rev, cache_dir) if load_tokenizer else None
    if tokenizer is not None:
        tokenizer.model_max_length = int(model.config.block_size)
    return model, tokenizer


# --------------------------------------------------------------------------------------------- adapter


class ParcaeAdapter(LoopedModelAdapter):
    arch = "parcae"
    supported_sites = ("resid", "head", "prelude")

    def __init__(self, model, tokenizer=None, alias: Optional[str] = None):
        super().__init__(model, tokenizer, alias)
        from parcae_lm.modules.mixer import CausalSelfAttention
        from parcae_lm.modules.utils import apply_rotary_emb_complex_like

        cfg, t = model.config, model.transformer
        rc = cfg.recurrent_block_config
        self.n_prelude, self.num_core_layers, self.n_coda = len(t.prelude), len(t.core_block), len(t.coda)
        self.hidden_size = int(cfg.recurrent_embedding_dimension)  # step state / resid site (core-block width)
        self.prelude_dim = int(cfg.n_embd)  # prelude embedding e (adapter input)
        self.default_steps = int(cfg.mean_recurrence)
        self.max_seq_len = int(cfg.block_size)
        self.coda_ve_offset = self.n_prelude + self.num_core_layers  # == forward's coda_ve_offset
        self._rope = apply_rotary_emb_complex_like
        attn0 = t.core_block[0].attn
        if all(isinstance(b.attn, CausalSelfAttention) for b in t.core_block):
            self.num_heads, self.head_dim = int(attn0.n_head), int(attn0.head_dim)
            if self.num_heads * self.head_dim != int(rc.n_embd):
                raise ValueError("core attention: n_head * head_dim != recurrent n_embd")
        else:  # MLA / KDA cores: c_proj input is not n_head x head_dim of the residual width
            self.num_heads = int(rc.num_attention_heads)
            self.head_dim = int(rc.n_embd) // self.num_heads
            self.supported_sites = ("resid", "prelude")
            warnings.warn(f"{type(attn0).__name__} core attention: head site / attention maps disabled")
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None)
        self.bos_token_id = getattr(tokenizer, "bos_token_id", None)
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if getattr(cfg, "randomize_positions_from", None) is not None:
            warnings.warn("randomize_positions_from is set: training-mode forwards draw random positions")

    # ------------------------------------------------------------------------------------------- helpers

    def encode(self, text: str, add_bos: bool = True, max_len: Optional[int] = None) -> list:
        """Token ids as in receval (``<|bos|>`` + text, no EOS); the tokenizer itself never adds specials."""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if add_bos:
            ids = [self.bos_token_id] + ids
        return ids[:max_len] if max_len else ids

    @staticmethod
    def steps_pair(num_steps: int, with_grad: int = 0) -> Tensor:
        """``num_steps_pair`` for the native forward: (no-grad steps, with-grad steps)."""
        return torch.tensor([int(num_steps), int(with_grad)], dtype=torch.long)

    def _check_spec(self, spec: InterventionSpec) -> None:
        if spec.site not in self.supported_sites:
            raise ValueError(f"{self.arch} does not support site={spec.site!r}")
        if spec.layer is not None and not 0 <= spec.layer < self.num_core_layers:
            raise ValueError(f"layer {spec.layer} outside 0..{self.num_core_layers - 1}")
        if spec.site == "head" and not 0 <= spec.head < self.num_heads:
            raise ValueError(f"head {spec.head} outside 0..{self.num_heads - 1}")
        if spec.steps is not None and min(spec.steps) < 1:
            raise ValueError("loop steps are 1-indexed")
        dim = {"head": self.head_dim, "resid": self.hidden_size, "prelude": self.prelude_dim}[spec.site]
        if spec.delta is not None and spec.delta.shape[-1] != dim:
            raise ValueError(f"delta last dim {spec.delta.shape[-1]} != {dim}")
        if spec.matrix is not None and tuple(spec.matrix.shape) != (dim, dim):
            raise ValueError(f"matrix shape {tuple(spec.matrix.shape)} != {(dim, dim)}")

    def _check_padding(self, input_ids: Tensor, attention_mask: Optional[Tensor]) -> Optional[Tensor]:
        """Right padding only (the native attention ignores the mask); returns per-row lengths or None."""
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [B, S]")
        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError(f"sequence length {input_ids.shape[1]} > block_size {self.max_seq_len}")
        if attention_mask is None:
            return None
        am = attention_mask.to(input_ids.device).bool()
        if am.shape != input_ids.shape:
            raise ValueError(f"attention_mask {tuple(am.shape)} != input_ids {tuple(input_ids.shape)}")
        if not bool(am[:, 0].all()) or bool((am[:, 1:] & ~am[:, :-1]).any()):
            raise ValueError(
                "Parcae attention ignores attention_mask (causal flash/SDPA only): left/inner padding would let "
                "real tokens attend to pads. Use right padding (pads after the last real token) or B=1."
            )
        return am.sum(-1)

    @contextmanager
    def _row_seeded_init(self, seed: Optional[int], lengths: Optional[Tensor]):
        """Make s_0 batch-invariant: row b gets exactly the s_0 of a B=1 native call on its unpadded prefix under
        ``seeded(seed)``; pad positions get zeros (never read by real tokens under causal attention)."""
        if seed is None:
            raise ValueError("batch_invariant_init needs an integer seed")
        m, dev = self.model, self.device
        native = type(m).initialize_state
        lens = None if lengths is None else [int(n) for n in lengths.tolist()]

        def init(input_embeds: Tensor) -> Tensor:
            B, S = input_embeds.shape[:2]
            out = None
            for b in range(B):
                n = S if lens is None else lens[b]
                with seeded(seed, dev):
                    xb = native(m, input_embeds[b : b + 1, :n])
                if out is None:
                    out = xb.new_zeros((B, S, xb.shape[-1]))
                out[b, :n] = xb[0]
            return out

        m.initialize_state = init  # instance attribute shadows the method for this call only
        try:
            yield
        finally:
            if "initialize_state" in m.__dict__:
                del m.__dict__["initialize_state"]

    # ------------------------------------------------------------------------------------------- hooks

    def _register_hooks(self, s: _Session) -> None:
        t, add = self.model.transformer, self._handles.append
        add(t.prelude[0].register_forward_pre_hook(partial(self._enter_prelude, s)))
        if s.record is not None and s.record.prelude_embeds:
            src = t["ln_prelude"] if "ln_prelude" in t else t.prelude[-1]  # e as consumed by iterate_forward
            add(src.register_forward_hook(partial(self._grab_prelude, s)))
        if s.has("prelude"):
            add(t.adapter.register_forward_pre_hook(partial(self._edit_prelude, s)))
        for l, block in enumerate(t.core_block):
            add(block.register_forward_pre_hook(partial(self._enter_core, s, l)))
            add(block.register_forward_hook(partial(self._exit_core, s, l)))
            if s.has("head", l) or s.wants_layer("head_outputs", l):
                add(block.attn.c_proj.register_forward_pre_hook(partial(self._edit_heads, s)))
            if s.wants_layer("attentions", l):
                add(block.attn.register_forward_pre_hook(partial(self._grab_attn, s)))

    @staticmethod
    def _enter_prelude(s: _Session, module, args):
        s.steps_done, s.l = 0, -1  # a new forward starts

    @staticmethod
    def _grab_prelude(s: _Session, module, args, output):
        s.extra["prelude"] = s.keep(output)

    @staticmethod
    def _edit_prelude(s: _Session, module, args):
        ops = s.select("prelude", s.steps_done + 1)  # adapter(x, e) opens step steps_done + 1
        if not ops:
            return None
        e = args[1]
        for op in ops:
            e = op.apply(e, s.last_idx)
        return (args[0], e) + tuple(args[2:])

    @staticmethod
    def _enter_core(s: _Session, l: int, module, args):  # block(x, freqs_cis, mask, ve=...)
        if l != s.l + 1:  # s.l is reset to -1 at prelude entry and after every completed step
            raise RuntimeError(f"core layer {l} entered out of order (previous {s.l})")
        s.r, s.l, s.freqs_cis = s.steps_done + 1, l, args[1]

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
            s.l = -1
        return None if x is output else x

    def _grab_attn(self, s: _Session, module, args):  # attn(norm_1(x), freqs_cis, mask, ve=...)
        if s.wants("attentions", s.r, s.l):
            probs = self._attn_probs(module, args[0], args[1], last_only=s.record.attn_rows == "last")
            s.attentions[(s.r, s.l)] = s.keep_attn(probs)

    # ------------------------------------------------------------------------------------------- readouts

    def coda_lens(self, x: Tensor, freqs_cis: Tensor, input_ids: Optional[Tensor] = None) -> Tensor:
        """Logits from a raw step state x (pre-C), mirroring forward's tail exactly:
        ``C -> coda blocks (with their value_embeds) -> ln_f -> lm_head * logit_scale (-> softcap)``; x is not modified.
        ``input_ids`` (for the coda value embeddings) defaults to the ids of the forward currently running."""
        m = self.model
        t, cfg = m.transformer, m.config
        ids = m._current_input_ids if input_ids is None else input_ids.to(x.device)
        z = t.C(x)
        for i, block in enumerate(t.coda):
            key = str(self.coda_ve_offset + i)
            ve = m.value_embeds[key](ids) if key in m.value_embeds else None
            z = block(z, freqs_cis, None, ve=ve)
        logits = m.lm_head(t.ln_f(z)).float() * cfg.init.logit_scale
        if cfg.logit_softcap is not None:
            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
        return logits

    def _attn_probs(self, attn, x: Tensor, freqs_cis: Tensor, last_only: bool = False) -> Tensor:
        """Recompute causal attention probabilities [B, H, S|1, S] (float32) of a CausalSelfAttention."""
        B, S, _ = x.shape
        cfg = attn.config
        q = attn.c_q(x).view(B, S, attn.n_head, attn.head_dim)
        k = attn.c_k(x).view(B, S, attn.n_kv_head, attn.head_dim)
        if cfg.clip_qkv is not None:
            q, k = q.clamp(-cfg.clip_qkv, cfg.clip_qkv), k.clamp(-cfg.clip_qkv, cfg.clip_qkv)
        if cfg.qk_bias:
            q_bias, k_bias = attn.qk_bias.split(1, dim=0)
            q, k = (q + q_bias).to(q.dtype), (k + k_bias).to(q.dtype)
        if cfg.rope_settings.use_rope:
            q, k = self._rope(q, k, freqs_cis=freqs_cis)
        if cfg.qk_norm:
            q = torch.nn.functional.rms_norm(q, (q.size(-1),))
            k = torch.nn.functional.rms_norm(k, (k.size(-1),))
        q, k = q.transpose(1, 2).float(), k.transpose(1, 2).float()
        if attn.n_rep > 1:
            k = k.repeat_interleave(attn.n_rep, dim=1)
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
        batch_invariant_init: bool = False,
        **forward_kwargs,
    ) -> TraceResult:
        """Native ``model(ids, return_logits=True, num_steps_pair=[R, 0])`` + Coda-Lens at ``record.lens_steps``.

        * ``seed`` fixes s_0 via a local RNG fork, so ``with seeded(seed, dev): model(ids, return_logits=True,
          num_steps_pair=torch.tensor([R, 0]))`` is reproduced element-wise; ``seed=None`` uses the global RNG.
        * ``attention_mask`` (right padding only) is used for lens metrics / "last" positions; the native forward
          gets ``attention_mask=None`` (it ignores the mask anyway).
        * ``batch_invariant_init=True`` draws s_0 per row as a B=1 call would (features independent of batch
          composition / padded length); off by default to stay bit-identical to the native batched forward.
        """
        bad = [k for k in _RESERVED_KWARGS if k in forward_kwargs]
        if bad:
            raise TypeError(f"forward_with_trace sets {bad} itself")
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        lengths = self._check_padding(input_ids, attention_mask)
        record = record or RecordSpec()
        R = int(num_steps or self.default_steps)
        if R < 1:
            raise ValueError("num_steps must be >= 1")
        acc = StepAccumulator(record, input_ids, attention_mask, R)
        init_ctx = self._row_seeded_init(seed, lengths) if batch_invariant_init else _null()
        with seeded(seed, self.device), self._session(record, interventions, attention_mask, acc=acc) as s, init_ctx:
            out = self.model(input_ids, attention_mask=None, return_logits=True,
                             num_steps_pair=self.steps_pair(R), **forward_kwargs)  # fmt: skip
        if acc.n_steps != R:
            raise RuntimeError(f"hooks observed {acc.n_steps} loop steps, expected {R}")
        res = TraceResult(final_logits=out["logits"], num_steps=R, prelude_embeds=s.extra.get("prelude"))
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
        eos_token_id: Optional[int] = None,
        **gen_kwargs,
    ) -> Tensor:
        """Greedy decoding with ``num_steps`` loops per token by re-running the cache-free native forward on the
        growing sequence (exact; O(n^2) but no KV-cache policy -> BeNice's compress-s1 sharing is *not* used).
        Each forward is run under ``seeded(seed)``. Interventions are active in every forward. Returns prompt + new ids."""
        if gen_kwargs:
            raise TypeError(f"unsupported generation kwargs {sorted(gen_kwargs)} (greedy only)")
        ids = input_ids.to(self.device)
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            raise ValueError("generate_at_step needs unpadded prompts (B=1 or equal lengths)")
        self._check_padding(ids, None)
        eos = self.eos_token_id if eos_token_id is None else eos_token_id
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        pair = self.steps_pair(num_steps)
        with self._session(None, interventions):
            for _ in range(max_new_tokens):
                if ids.shape[1] >= self.max_seq_len:
                    break
                with seeded(seed, self.device):
                    logits = self.model(ids, return_logits=True, num_steps_pair=pair)["logits"][:, -1]
                nxt = logits.argmax(-1)
                if eos is not None:
                    nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
                    done |= nxt == eos
                ids = torch.cat([ids, nxt[:, None]], dim=1)
                if bool(done.all()):
                    break
        return ids


@contextmanager
def _null():
    yield


__all__: Tuple[str, ...] = (
    "PARCAE_LORA_TARGETS", "ParcaeAdapter", "force_sdpa_attention", "get_parcae_peft_model", "load_parcae",
    "load_parcae_tokenizer",
)  # fmt: skip
