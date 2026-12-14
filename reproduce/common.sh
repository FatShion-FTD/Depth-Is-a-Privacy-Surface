#!/usr/bin/env bash
# Shared environment defaults and idempotent runner helpers for reproduction scripts.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"
SCRIPTS="${REPO_ROOT}/scripts"

export LOOP_PRIVACY_CACHE_ROOT="${LOOP_PRIVACY_CACHE_ROOT:-${REPO_ROOT}/cache}"
export HF_HOME="${HF_HOME:-${LOOP_PRIVACY_CACHE_ROOT}/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${LOOP_PRIVACY_CACHE_ROOT}/datasets}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

RUNS="${LOOP_PRIVACY_CACHE_ROOT}/runs"
mkdir -p "${RUNS}" "${HF_HOME}" "${HF_DATASETS_CACHE}"

run_if_missing () {
  local marker="$1"
  local label="$2"
  shift 2
  if [ -f "${marker}" ]; then
    echo "[SKIP] ${label} (${marker} exists)"
    return 0
  fi
  echo "[START $(date '+%F %T')] ${label}"
  "${PYTHON}" "$@"
  echo "[DONE  $(date '+%F %T')] ${label}"
}
