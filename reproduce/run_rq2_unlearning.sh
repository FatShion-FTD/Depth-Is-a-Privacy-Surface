#!/usr/bin/env bash
# Reproduce RQ2: Step-wise unlearning audit against exact retraining, utility-matched runs, and early-exit generation.
# Usage: DEVICE=cuda:0 LOOP_PRIVACY_CACHE_ROOT=./cache bash reproduce/run_rq2_unlearning.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# 1. Ouro-1.4B exact retraining + loose-guard final-step / all-step unlearning (forget05 & forget10, seeds 0-2)
for sp in forget05 forget10; do
  for s in 0 1 2; do
    d_ret="${RUNS}/phase4_tofu_${sp}_ouro-1.4b_retrain_gold_s${s}"
    run_if_missing "${d_ret}/unlearning_results.json" "tofu_${sp}_retrain_s${s}" \
      "${SCRIPTS}/phase3_tofu_unlearning.py" --split "${sp}" --model ouro-1.4b --seed "${s}" \
      --guard-mode disjoint --n-guard-authors 10 --check-every 1 \
      --retrain-only --save-item-nll --device "${DEVICE}" --out-dir "${d_ret}"

    if [ "${s}" = "0" ] && [ "${sp}" = "forget05" ]; then
      METH="graddiff,npo,rmu,loopnull"
    else
      METH="graddiff,npo"
    fi
    d_last="${RUNS}/phase4_tofu_${sp}_ouro-1.4b_last_lr3e-5_s${s}"
    run_if_missing "${d_last}/unlearning_results.json" "tofu_${sp}_last_s${s}" \
      "${SCRIPTS}/phase3_tofu_unlearning.py" --split "${sp}" --model ouro-1.4b --seed "${s}" \
      --methods "${METH}" --unlearn-readout last --unlearn-lr 3e-5 \
      --guard-mode disjoint --n-guard-authors 10 --check-every 1 \
      --save-item-nll --device "${DEVICE}" --out-dir "${d_last}"

    d_unif="${RUNS}/phase4_tofu_${sp}_ouro-1.4b_uniform_all_lr3e-5_s${s}"
    run_if_missing "${d_unif}/unlearning_results.json" "tofu_${sp}_unif_s${s}" \
      "${SCRIPTS}/phase3_tofu_unlearning.py" --split "${sp}" --model ouro-1.4b --seed "${s}" \
      --methods graddiff,npo --unlearn-readout uniform_all --unlearn-lr 3e-5 \
      --guard-mode disjoint --n-guard-authors 10 --check-every 1 \
      --save-item-nll --device "${DEVICE}" --out-dir "${d_unif}"
  done
done

# 2. Ouro-2.6B forget05 (seed 0)
run_if_missing "${RUNS}/phase4_tofu_forget05_ouro-2.6b_retrain_gold_s0/unlearning_results.json" "tofu_forget05_ouro26_retrain_s0" \
  "${SCRIPTS}/phase3_tofu_unlearning.py" --split forget05 --model ouro-2.6b --seed 0 \
  --guard-mode disjoint --n-guard-authors 10 --check-every 1 \
  --retrain-only --save-item-nll --device "${DEVICE}" --out-dir "${RUNS}/phase4_tofu_forget05_ouro-2.6b_retrain_gold_s0"

run_if_missing "${RUNS}/phase4_tofu_forget05_ouro-2.6b_last_lr3e-5_s0/unlearning_results.json" "tofu_forget05_ouro26_last_s0" \
  "${SCRIPTS}/phase3_tofu_unlearning.py" --split forget05 --model ouro-2.6b --seed 0 \
  --methods graddiff,npo --unlearn-readout last --unlearn-lr 3e-5 \
  --guard-mode disjoint --n-guard-authors 10 --check-every 1 \
  --save-item-nll --device "${DEVICE}" --out-dir "${RUNS}/phase4_tofu_forget05_ouro-2.6b_last_lr3e-5_s0"

run_if_missing "${RUNS}/phase4_tofu_forget05_ouro-2.6b_uniform_all_lr3e-5_s0/unlearning_results.json" "tofu_forget05_ouro26_unif_s0" \
  "${SCRIPTS}/phase3_tofu_unlearning.py" --split forget05 --model ouro-2.6b --seed 0 \
  --methods graddiff,npo --unlearn-readout uniform_all --unlearn-lr 3e-5 \
  --guard-mode disjoint --n-guard-authors 10 --check-every 1 \
  --save-item-nll --device "${DEVICE}" --out-dir "${RUNS}/phase4_tofu_forget05_ouro-2.6b_uniform_all_lr3e-5_s0"

# 3. Retrain-anchored paired evaluation (CPU, Ouro-1.4B and Ouro-2.6B)
mkdir -p "${RUNS}/phase4_tofu_retrain_eval"
PAIRS_14=()
for sp in forget05 forget10; do
  for s in 0 1 2; do
    rdir="${RUNS}/phase4_tofu_${sp}_ouro-1.4b_retrain_gold_s${s}"
    PAIRS_14+=(--pair "${RUNS}/phase4_tofu_${sp}_ouro-1.4b_last_lr3e-5_s${s}:${rdir}")
    PAIRS_14+=(--pair "${RUNS}/phase4_tofu_${sp}_ouro-1.4b_uniform_all_lr3e-5_s${s}:${rdir}")
  done
done
run_if_missing "${RUNS}/phase4_tofu_retrain_eval/retrain_eval_summary.json" "tofu_retrain_eval_14" \
  "${SCRIPTS}/phase4_unlearning_retrain_eval.py" "${PAIRS_14[@]}" \
  --out "${RUNS}/phase4_tofu_retrain_eval/retrain_eval_summary.json"

rdir26="${RUNS}/phase4_tofu_forget05_ouro-2.6b_retrain_gold_s0"
run_if_missing "${RUNS}/phase4_tofu_retrain_eval/retrain_eval_ouro26.json" "tofu_retrain_eval_26" \
  "${SCRIPTS}/phase4_unlearning_retrain_eval.py" \
  --pair "${RUNS}/phase4_tofu_forget05_ouro-2.6b_last_lr3e-5_s0:${rdir26}" \
  --pair "${RUNS}/phase4_tofu_forget05_ouro-2.6b_uniform_all_lr3e-5_s0:${rdir26}" \
  --out "${RUNS}/phase4_tofu_retrain_eval/retrain_eval_ouro26.json"

# 4. Utility-matched unlearning (24 runs: forget05/10 x GradDiff/NPO x last/all x seeds 0-2)
run_if_missing "${RUNS}/phase5_unlearn_um_summary/phase5_unlearn_um_summary.json" "tofu_utility_matched" \
  "${SCRIPTS}/phase5_unlearning_utility_matched.py" --runs-dir "${RUNS}" --device "${DEVICE}"

# 5. Early-exit generation rebound evaluation on utility-matched adapters
run_if_missing "${RUNS}/phase5_unlearn_early_exit_gen/summary.json" "tofu_early_exit_gen" \
  "${SCRIPTS}/phase5_unlearn_early_exit_gen.py" --runs-dir "${RUNS}" --device "${DEVICE}"

echo "[RQ2 ALL DONE]"
