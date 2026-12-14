#!/usr/bin/env bash
# Build all paper LaTeX tables, value macros, and vector PDF figures from aggregate summary JSONs (CPU only).
# Usage: LOOP_PRIVACY_CACHE_ROOT=./cache bash reproduce/build_tables_and_figures.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

PAPER_OUT="${PAPER_OUT:-${REPO_ROOT}/outputs/latex}"
FIGURES_OUT="${FIGURES_OUT:-${REPO_ROOT}/outputs/figures}"
REPORTS_OUT="${REPORTS_OUT:-${REPO_ROOT}/reports}"
mkdir -p "${PAPER_OUT}/tables" "${FIGURES_OUT}" "${REPORTS_OUT}"

"${PYTHON}" "${SCRIPTS}/make_acl_tables.py" \
  --runs-dir "${RUNS}" \
  --paper-dir "${PAPER_OUT}" \
  --reports-dir "${REPORTS_OUT}"

"${PYTHON}" "${SCRIPTS}/plot_phase4_acl_figures.py" \
  --runs-dir "${RUNS}" \
  --reports-dir "${REPORTS_OUT}" \
  --out-dir "${FIGURES_OUT}"

echo "[TABLES AND FIGURES BUILT -> ${PAPER_OUT} & ${FIGURES_OUT}]"
