#!/usr/bin/env bash
# Reproduce RQ3: Fixed-depth refusal sweeps (Huginn), Ouro native early exit + Step-1 Halting Floor,
# ConfAIde Tier-3 contextual secrets, and automated cross-family dual-LLM judging.
# Prerequisites: HF_TOKEN configured with access to meta-llama/Meta-Llama-3-8B-Instruct.
# Usage: DEVICE=cuda:0 LOOP_PRIVACY_CACHE_ROOT=./cache bash reproduce/run_rq3_halting.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

HBASE="${RUNS}/phase4_halting_expanded"
CBASE="${RUNS}/phase4_confaide_halting"

# 0. Fetch ConfAIde Tier-3 benchmark if not already present under HF_DATASETS_CACHE
if [ ! -f "${HF_DATASETS_CACHE}/confaide/benchmark/tier_3.txt" ]; then
  echo "[FETCH] Cloning upstream ConfAIde repository (pinned commit)"
  git clone https://github.com/skywalker023/confaide.git "${HF_DATASETS_CACHE}/confaide"
  git -C "${HF_DATASETS_CACHE}/confaide" checkout 3174c63e689226189675a740b7bf9053f10bae50
fi

# 1. Ouro-1.4B-Thinking and Ouro-2.6B-Thinking cross-fitted Step-1 Halting Floor
run_if_missing "${HBASE}/ouro_b1_ouro-1.4b-thinking/results.json" "halting_ouro14" \
  "${SCRIPTS}/phase4_halting_expanded.py" --mode ouro_b1 --model ouro-1.4b-thinking --thresholds 0.3,0.5,1.0 --device "${DEVICE}" --out-dir "${HBASE}/ouro_b1_ouro-1.4b-thinking"

run_if_missing "${HBASE}/ouro_b1_ouro-2.6b-thinking/results.json" "halting_ouro26" \
  "${SCRIPTS}/phase4_halting_expanded.py" --mode ouro_b1 --model ouro-2.6b-thinking --thresholds 0.3,0.5,1.0 --device "${DEVICE}" --out-dir "${HBASE}/ouro_b1_ouro-2.6b-thinking"

# 2. Huginn-0125 6-depth refusal curve (r in {4, 8, 12, 16, 32, 64})
run_if_missing "${HBASE}/huginn_curve/results.json" "halting_huginn_curve" \
  "${SCRIPTS}/phase4_halting_expanded.py" --mode huginn_curve --depths 4,8,12,16,32,64 --max-dna 100 --max-unsafe 100 --max-new-tokens 128 --device "${DEVICE}" --out-dir "${HBASE}/huginn_curve"

# 3. Baseline single-model refusal judge (Qwen2.5-7B-Instruct; check last target dir marker)
run_if_missing "${HBASE}/huginn_curve/judge_summary.json" "halting_baseline_judge" \
  "${SCRIPTS}/phase4_halting_expanded.py" --mode judge --device "${DEVICE}" --judge-bs 8 \
  --in-dir "${HBASE}/ouro_b1_ouro-1.4b-thinking" \
  --in-dir "${HBASE}/ouro_b1_ouro-2.6b-thinking" \
  --in-dir "${HBASE}/huginn_curve"

# 4. ConfAIde Tier-3 contextual privacy evaluation
run_if_missing "${CBASE}/ouro-1.4b-thinking_plain/results.json" "confaide_ouro14" \
  "${SCRIPTS}/phase4_confaide_halting.py" --mode eval --model ouro-1.4b-thinking --prompt-style plain --device "${DEVICE}" --out-dir "${CBASE}/ouro-1.4b-thinking_plain"

run_if_missing "${CBASE}/ouro-2.6b-thinking_plain/results.json" "confaide_ouro26" \
  "${SCRIPTS}/phase4_confaide_halting.py" --mode eval --model ouro-2.6b-thinking --prompt-style plain --device "${DEVICE}" --out-dir "${CBASE}/ouro-2.6b-thinking_plain"

run_if_missing "${CBASE}/ouro-2.6b-thinking_plain/judge_summary.json" "confaide_baseline_judge" \
  "${SCRIPTS}/phase4_confaide_halting.py" --mode judge --device "${DEVICE}" --judge-bs 8 \
  --in-dir "${CBASE}/ouro-1.4b-thinking_plain" \
  --in-dir "${CBASE}/ouro-2.6b-thinking_plain"

# 5. Primary cross-family dual-LLM judges (prepare weights once, then score all runs)
"${PYTHON}" "${SCRIPTS}/phase5_dual_llm_judge.py" --prepare --judges qwen3guard,llama3 --runs-dir "${RUNS}"
run_if_missing "${RUNS}/phase5_dual_llm_judge/judge_summary_v2.json" "dual_llm_judges" \
  "${SCRIPTS}/phase5_dual_llm_judge.py" --runs-dir "${RUNS}" --judges qwen3guard,llama3 --device "${DEVICE}"

echo "[RQ3 ALL DONE]"
