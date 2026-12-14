#!/usr/bin/env bash
# Reproduce all CPU-only post-hoc audits (LoopTrace CV, DiD sensitivity, nested-CV C,
# feature ablations, supplemental audits, and utility-matched RQ2 summaries).
# Usage: LOOP_PRIVACY_CACHE_ROOT=./cache bash reproduce/run_cpu_analyses.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_if_missing "${RUNS}/phase3_reeval_mia_cv/reeval_summary.json" "cpu_reeval_seed0" \
  "${SCRIPTS}/phase3_reeval_mia_cv.py" --runs-dir "${RUNS}" --out-dir "${RUNS}/phase3_reeval_mia_cv"

run_if_missing "${RUNS}/phase4_reeval_mia_cv/reeval_summary.json" "cpu_reeval_main" \
  "${SCRIPTS}/phase4_reeval.py" --runs-dir "${RUNS}" --out-dir "${RUNS}/phase4_reeval_mia_cv"

run_if_missing "${RUNS}/phase4_feature_ablation_all/ablation_summary.json" "cpu_feature_ablation" \
  "${SCRIPTS}/phase4_feature_ablation.py" --runs-dir "${RUNS}" --out-dir "${RUNS}/phase4_feature_ablation_all"

mkdir -p "${RUNS}/phase4_supplemental_audits"
run_if_missing "${RUNS}/phase4_supplemental_audits/supplemental_audits.json" "cpu_supplemental_audits" \
  "${SCRIPTS}/phase4_supplemental_audits.py" --out "${RUNS}/phase4_supplemental_audits/supplemental_audits.json"

run_if_missing "${RUNS}/phase5_cpu_audits/summary.json" "cpu_extended_audits" \
  "${SCRIPTS}/phase5_cpu_audits.py" --runs-dir "${RUNS}" --out-dir "${RUNS}/phase5_cpu_audits"

echo "[CPU ANALYSES ALL DONE]"
