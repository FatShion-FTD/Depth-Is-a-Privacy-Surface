"""Shared pytest configuration for CPU-safe verification."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"

for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope="session", autouse=True)
def _isolated_cache_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cache_dir = tmp_path_factory.mktemp("loop_privacy_cache")
    os.environ["LOOP_PRIVACY_CACHE_ROOT"] = str(cache_dir)
    os.environ.setdefault("MPLBACKEND", "Agg")
    return cache_dir
