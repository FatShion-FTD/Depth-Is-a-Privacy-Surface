"""Looped-LM adapters and the ``load_looped_model`` factory."""

from __future__ import annotations

import os
import sys
import warnings
from typing import Optional

import torch

from ..config import DEFAULT_CACHE_ROOT, PINNED_MODELS, ModelSpec, configure_cache_env
from .base import InterventionSpec, LoopedModelAdapter, RecordSpec, TraceResult, seeded
from .huginn_adapter import HuginnAdapter
from .ouro_adapter import OuroAdapter, ensure_ouro_cache_patch
from .parcae_adapter import ParcaeAdapter  # parcae_lm itself is imported lazily (needs Python >= 3.11)

__all__ = [
    "HuginnAdapter",
    "InterventionSpec",
    "LoopedModelAdapter",
    "OuroAdapter",
    "ParcaeAdapter",
    "RecordSpec",
    "TraceResult",
    "ensure_ouro_cache_patch",
    "load_looped_model",
    "seeded",
]

_ADAPTERS = {"ouro": OuroAdapter, "huginn": HuginnAdapter, "parcae": ParcaeAdapter}


def _resolve_revision(spec: ModelSpec) -> str:
    """Expand the pinned short SHA to the full commit SHA recorded under inspected_sources/ (if available)."""
    sha_file = DEFAULT_CACHE_ROOT / "inspected_sources" / spec.repo_id.replace("/", "__") / "COMMIT_SHA.txt"
    if sha_file.is_file():
        full = sha_file.read_text().strip()
        if full.startswith(spec.revision):
            return full
    return spec.revision


def load_looped_model(
    alias: str,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: Optional[str] = None,
    load_tokenizer: bool = True,
) -> LoopedModelAdapter:
    """Load a pinned looped model (``config.PINNED_MODELS``) and wrap it in its adapter (eval mode, on ``device``).

    ``attn_implementation`` applies to Ouro only (use "eager" to record attention weights); Huginn hard-codes SDPA.
    Parcae/BeNice (arch "parcae", plain nn.Module) go through ``parcae_adapter.load_parcae`` (SDPA, pytorch head).
    """
    configure_cache_env()
    spec = PINNED_MODELS[alias]
    if spec.arch not in _ADAPTERS:
        raise NotImplementedError(f"no adapter for arch={spec.arch!r} yet")
    if spec.arch == "parcae":
        if sys.version_info < (3, 11):
            raise RuntimeError("parcae_lm imports typing.Self at import time; needs Python >= 3.11")
        if attn_implementation is not None:
            warnings.warn("attn_implementation ignored for parcae (attention pinned to PyTorch SDPA)")
        from .parcae_adapter import load_parcae

        model, tokenizer = load_parcae(spec, device=device, dtype=dtype, load_tokenizer=load_tokenizer,
                                       revision=_resolve_revision(spec))  # fmt: skip
        return ParcaeAdapter(model, tokenizer=tokenizer, alias=alias)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if spec.arch == "huginn" and sys.version_info < (3, 10):
        raise RuntimeError("huginn remote code uses PEP 604 unions at import time (`A | B`); needs Python >= 3.10")
    revision = _resolve_revision(spec)
    hub = dict(revision=revision, cache_dir=os.environ.get("HF_HUB_CACHE"))
    kwargs = dict(trust_remote_code=True, torch_dtype=dtype, **hub)
    if attn_implementation is not None:
        if spec.arch == "ouro":
            kwargs["attn_implementation"] = attn_implementation
        else:
            warnings.warn(f"attn_implementation ignored for {spec.arch}")
    model = AutoModelForCausalLM.from_pretrained(spec.repo_id, **kwargs).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(spec.repo_id, **hub) if load_tokenizer else None
    return _ADAPTERS[spec.arch](model, tokenizer=tokenizer, alias=alias)
