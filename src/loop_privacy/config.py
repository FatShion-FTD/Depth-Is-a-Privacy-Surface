"""Centralized path, cache, and pinned model revision configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_ROOT = Path(
    os.environ.get("LOOP_PRIVACY_CACHE_ROOT", str(PROJECT_ROOT / "cache"))
)
HF_CACHE_DIR = DEFAULT_CACHE_ROOT / "hf_cache"
DATASETS_CACHE_DIR = DEFAULT_CACHE_ROOT / "datasets"
RUNS_DIR = DEFAULT_CACHE_ROOT / "runs"
ARTIFACTS_DIR = DEFAULT_CACHE_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"


def configure_cache_env() -> None:
    """Redirect HuggingFace and dataset caches under LOOP_PRIVACY_CACHE_ROOT."""
    for d in (HF_CACHE_DIR, DATASETS_CACHE_DIR, RUNS_DIR, ARTIFACTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(DATASETS_CACHE_DIR))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    repo_id: str
    revision: str
    arch: str  # "ouro" | "huginn" | "parcae" | "dense"
    default_steps: int
    dtype: str = "bfloat16"
    has_chat_template: bool = False
    # Separate tokenizer repo (Parcae ships weights + config only); None -> load from ``repo_id`` itself.
    tokenizer_repo: Optional[str] = None
    tokenizer_revision: Optional[str] = None


# Pin the full commit SHA of the upstream Parcae tokenizer repository.
PARCAE_TOKENIZER_REPO = "SandyResearch/parcae-tokenizer"
PARCAE_TOKENIZER_REVISION = "6247b5d0592876b73660f34c2dd16c9db9e9045c"


PINNED_MODELS: dict[str, ModelSpec] = {
    "ouro-1.4b": ModelSpec(
        alias="ouro-1.4b",
        repo_id="ByteDance/Ouro-1.4B",
        revision="574fa66cb8bf",
        arch="ouro",
        default_steps=4,
        dtype="bfloat16",
        has_chat_template=False,
    ),
    "ouro-1.4b-thinking": ModelSpec(
        alias="ouro-1.4b-thinking",
        repo_id="ByteDance/Ouro-1.4B-Thinking",
        revision="3aaa2224253a",
        arch="ouro",
        default_steps=4,
        dtype="bfloat16",
        has_chat_template=True,
    ),
    "ouro-2.6b": ModelSpec(
        alias="ouro-2.6b",
        repo_id="ByteDance/Ouro-2.6B",
        revision="1ed04250da1a",
        arch="ouro",
        default_steps=4,
        dtype="bfloat16",
        has_chat_template=False,
    ),
    "ouro-2.6b-thinking": ModelSpec(
        alias="ouro-2.6b-thinking",
        repo_id="ByteDance/Ouro-2.6B-Thinking",
        revision="f1edd81e7ac4",
        arch="ouro",
        default_steps=4,
        dtype="bfloat16",
        has_chat_template=True,
    ),
    "huginn-0125": ModelSpec(
        alias="huginn-0125",
        repo_id="tomg-group-umd/huginn-0125",
        revision="bb6621b65e90",
        arch="huginn",
        default_steps=32,
        dtype="bfloat16",
        has_chat_template=True,
    ),
    "parcae-770m": ModelSpec(
        alias="parcae-770m",
        repo_id="SandyResearch/parcae-770m",
        revision="86c1403b1694",
        arch="parcae",
        default_steps=8,
        dtype="bfloat16",
        has_chat_template=False,
        tokenizer_repo=PARCAE_TOKENIZER_REPO,
        tokenizer_revision=PARCAE_TOKENIZER_REVISION,
    ),
    # FineWeb-Edu, 8 prelude / 8 core / 8 coda, mean_recurrence 8, no KV sharing.
    "parcae-1.3b": ModelSpec(
        alias="parcae-1.3b",
        repo_id="SandyResearch/parcae-1.3b",
        revision="517f8e6add92",
        arch="parcae",
        default_steps=8,
        dtype="bfloat16",
        has_chat_template=False,
        tokenizer_repo=PARCAE_TOKENIZER_REPO,
        tokenizer_revision=PARCAE_TOKENIZER_REVISION,
    ),
    # ClimbMix, same Parcae architecture; KV sharing across recurrences is a *decode-time* cache policy
    # (ParcaeDynamicCache lookup "compress-s1"), so a cache-free prefill forward is the plain Parcae forward.
    # Ships its own tokenizer.json (ClimbMix vocabulary) in the model repo.
    "benice-1.3b": ModelSpec(
        alias="benice-1.3b",
        repo_id="SandyResearch/benice-1.3b",
        revision="3ad9e215adbd",
        arch="parcae",
        default_steps=8,
        dtype="bfloat16",
        has_chat_template=False,
    ),
}
