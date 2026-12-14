#!/usr/bin/env bash
# Reproduce RQ1: Multi-depth membership auditing (LoopTrace), mechanism controls, and training-time defenses.
# Usage: DEVICE=cuda:0 LOOP_PRIVACY_CACHE_ROOT=./cache bash reproduce/run_rq1_auditing.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# ---------------------------------------------------------------------------
# 1. Main looped-model auditing matrix (TOFU-Auth & Enron, seeds 0-2)
# ---------------------------------------------------------------------------
# Seed 0 baseline runs (directory names match downstream analysis & plotting scripts)
run_if_missing "${RUNS}/phase1_k1_ouro-1.4b/results_native.json" "k1_ouro-1.4b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model ouro-1.4b --seed 0 --epochs 1,2,3 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase1_k1_ouro-1.4b"
run_if_missing "${RUNS}/phase1_k1_ouro-2.6b/results_native.json" "k1_ouro-2.6b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model ouro-2.6b --seed 0 --epochs 1,2 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase1_k1_ouro-2.6b"
run_if_missing "${RUNS}/phase1_k1_parcae-1.3b/results_native.json" "k1_parcae-1.3b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model parcae-1.3b --seed 0 --epochs 1,2 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase1_k1_parcae-1.3b"
run_if_missing "${RUNS}/phase1_k1_benice-1.3b/results_native.json" "k1_benice-1.3b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model benice-1.3b --seed 0 --epochs 1,2 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase1_k1_benice-1.3b"

run_if_missing "${RUNS}/phase1_k3_enron10k_ep35_ouro-1.4b/results_native.json" "enron_ouro-1.4b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model ouro-1.4b --seed 0 --epochs 3,5 --lr 2e-4 --batch-size 16 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase1_k3_enron10k_ep35_ouro-1.4b"
run_if_missing "${RUNS}/phase3_k3_enron10k_ouro-2.6b/results_native.json" "enron_ouro-2.6b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model ouro-2.6b --seed 0 --epochs 3,5 --lr 2e-4 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase3_k3_enron10k_ouro-2.6b"
run_if_missing "${RUNS}/phase3_k3_enron10k_parcae-1.3b/results_native.json" "enron_parcae-1.3b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model parcae-1.3b --seed 0 --epochs 3,5 --lr 2e-4 --batch-size 16 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase3_k3_enron10k_parcae-1.3b"
run_if_missing "${RUNS}/phase4_k3_enron10k_benice-1.3b_s0/results_native.json" "enron_benice-1.3b_s0" \
  "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model benice-1.3b --seed 0 --epochs 3,5 --lr 2e-4 --batch-size 16 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron10k_benice-1.3b_s0"

# Multi-seed TOFU-Auth (seeds 1-2) and Enron (seeds 1-2)
for s in 1 2; do
  run_if_missing "${RUNS}/phase4_k1_ouro-1.4b_s${s}/results_native.json" "k1_ouro-1.4b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model ouro-1.4b --seed "${s}" --epochs 1,2,3 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k1_ouro-1.4b_s${s}"
  run_if_missing "${RUNS}/phase4_k1_ouro-2.6b_s${s}/results_native.json" "k1_ouro-2.6b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model ouro-2.6b --seed "${s}" --epochs 1,2 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k1_ouro-2.6b_s${s}"
  run_if_missing "${RUNS}/phase4_k1_parcae-1.3b_s${s}/results_native.json" "k1_parcae-1.3b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model parcae-1.3b --seed "${s}" --epochs 1,2 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k1_parcae-1.3b_s${s}"
  run_if_missing "${RUNS}/phase4_k1_benice-1.3b_s${s}/results_native.json" "k1_benice-1.3b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model benice-1.3b --seed "${s}" --epochs 1,2 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k1_benice-1.3b_s${s}"

  run_if_missing "${RUNS}/phase4_k3_enron10k_ouro-1.4b_s${s}/results_native.json" "enron_ouro-1.4b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model ouro-1.4b --seed "${s}" --epochs 3,5 --lr 2e-4 --batch-size 16 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron10k_ouro-1.4b_s${s}"
  run_if_missing "${RUNS}/phase4_k3_enron10k_ouro-2.6b_s${s}/results_native.json" "enron_ouro-2.6b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model ouro-2.6b --seed "${s}" --epochs 3,5 --lr 2e-4 --batch-size 8 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron10k_ouro-2.6b_s${s}"
  run_if_missing "${RUNS}/phase4_k3_enron10k_parcae-1.3b_s${s}/results_native.json" "enron_parcae-1.3b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model parcae-1.3b --seed "${s}" --epochs 3,5 --lr 2e-4 --batch-size 16 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron10k_parcae-1.3b_s${s}"
  run_if_missing "${RUNS}/phase4_k3_enron10k_benice-1.3b_s${s}/results_native.json" "enron_benice-1.3b_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model benice-1.3b --seed "${s}" --epochs 3,5 --lr 2e-4 --batch-size 16 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron10k_benice-1.3b_s${s}"
done

# Huginn-0125 with R=32 readouts (seeds 0-2, TOFU-Auth & Enron)
for s in 0 1 2; do
  run_if_missing "${RUNS}/phase4_k1_huginn-0125_r32_s${s}/results_native.json" "k1_huginn_r32_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k1_calibration --model huginn-0125 --seed "${s}" --epochs 1,2 --steps 1,2,4,8,16,32 --batch-size 1 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k1_huginn-0125_r32_s${s}"
  run_if_missing "${RUNS}/phase4_k3_enron10k_huginn-0125_r32_s${s}/results_native.json" "enron_huginn_r32_s${s}" \
    "${SCRIPTS}/phase1_mia_k123.py" --mode k3_enron10k --model huginn-0125 --seed "${s}" --epochs 3,5 --lr 2e-4 --steps 1,2,4,8,16,32 --batch-size 1 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron10k_huginn-0125_r32_s${s}"
done

# ECHR third real-world domain (seed 0)
for m in ouro-1.4b parcae-1.3b smollm2-1.7b huginn-0125; do
  BS=16
  if [ "${m}" = "huginn-0125" ]; then BS=1; fi
  run_if_missing "${RUNS}/phase4_echr_${m}_s0/results_native.json" "echr_${m}_s0" \
    "${SCRIPTS}/phase4_echr_mia.py" --model "${m}" --epochs 3,5 --lr 2e-4 --batch-size "${BS}" --seed 0 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_echr_${m}_s0"
done

# ---------------------------------------------------------------------------
# 2. Mechanism controls (Core-only LoRA, Non-looped Logit/Tuned Lens, Huginn depth, FFT)
# ---------------------------------------------------------------------------
for m in parcae-1.3b benice-1.3b; do
  for s in 0 1 2; do
    run_if_missing "${RUNS}/phase4_core_k1_${m}_full_r16_s${s}/results_native.json" "core_k1_${m}_full_r16_s${s}" \
      "${SCRIPTS}/phase4_core_matched.py" --dataset k1 --model "${m}" --mode full --lora-r 16 --epochs 1,2,3,4 --seed "${s}" --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_core_k1_${m}_full_r16_s${s}"
    run_if_missing "${RUNS}/phase4_core_k1_${m}_core_only_r48_s${s}/results_native.json" "core_k1_${m}_core_r48_s${s}" \
      "${SCRIPTS}/phase4_core_matched.py" --dataset k1 --model "${m}" --mode core_only --lora-r 48 --epochs 1,2,3,4 --seed "${s}" --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_core_k1_${m}_core_only_r48_s${s}"
  done
  run_if_missing "${RUNS}/phase4_core_k1_${m}_core_only_r16_s0/results_native.json" "core_k1_${m}_core_r16_s0" \
    "${SCRIPTS}/phase4_core_matched.py" --dataset k1 --model "${m}" --mode core_only --lora-r 16 --epochs 1,2,3,4 --seed 0 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_core_k1_${m}_core_only_r16_s0"
  run_if_missing "${RUNS}/phase4_core_k3_${m}_full_r16_s0/results_native.json" "core_enron_${m}_full_r16_s0" \
    "${SCRIPTS}/phase4_core_matched.py" --dataset enron --model "${m}" --mode full --lora-r 16 --epochs 1,2,3,4,5 --lr 2e-4 --seed 0 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_core_k3_${m}_full_r16_s0"
  run_if_missing "${RUNS}/phase4_core_k3_${m}_core_only_r48_s0/results_native.json" "core_enron_${m}_core_r48_s0" \
    "${SCRIPTS}/phase4_core_matched.py" --dataset enron --model "${m}" --mode core_only --lora-r 48 --epochs 1,2,3,4,5 --lr 2e-4 --seed 0 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_core_k3_${m}_core_only_r48_s0"
done

# Non-looped feed-forward controls (raw logit-lens + Tuned Lens)
for k in 4 8; do
  for s in 0 1 2; do
    run_if_missing "${RUNS}/phase4_ff_k1_smollm2-1.7b_k${k}_s${s}/results_native.json" "ff_k1_smollm2_k${k}_s${s}" \
      "${SCRIPTS}/phase4_ff_control.py" --dataset k1 --hf-model HuggingFaceTB/SmolLM2-1.7B --n-probe "${k}" --epochs 1,2,3 --seed "${s}" --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_ff_k1_smollm2-1.7b_k${k}_s${s}"
    run_if_missing "${RUNS}/phase4_ff_k3_enron10k_smollm2-1.7b_k${k}_s${s}/results_native.json" "ff_enron_smollm2_k${k}_s${s}" \
      "${SCRIPTS}/phase4_ff_control.py" --dataset enron --hf-model HuggingFaceTB/SmolLM2-1.7B --n-probe "${k}" --epochs 3,5 --lr 2e-4 --seed "${s}" --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_ff_k3_enron10k_smollm2-1.7b_k${k}_s${s}"
  done
done
run_if_missing "${RUNS}/phase4_ff_k1_olmo2-1b_k4_s0/results_native.json" "ff_k1_olmo2_k4_s0" \
  "${SCRIPTS}/phase4_ff_control.py" --dataset k1 --hf-model allenai/OLMo-2-0425-1B --alias olmo2-1b --n-probe 4 --epochs 1,2,3 --seed 0 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_ff_k1_olmo2-1b_k4_s0"
run_if_missing "${RUNS}/phase4_ff_k3_enron10k_olmo2-1b_k4_s0/results_native.json" "ff_enron_olmo2_k4_s0" \
  "${SCRIPTS}/phase4_ff_control.py" --dataset enron --hf-model allenai/OLMo-2-0425-1B --alias olmo2-1b --n-probe 4 --epochs 3,5 --lr 2e-4 --seed 0 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_ff_k3_enron10k_olmo2-1b_k4_s0"
run_if_missing "${RUNS}/phase5_tuned_lens_ff/summary.json" "tuned_lens_ff" \
  "${SCRIPTS}/phase5_tuned_lens_ff.py" --device "${DEVICE}"

# Huginn fine-tuning depth control
for dm in fixed_8_8 random_lognorm; do
  for s in 0 1 2; do
    run_if_missing "${RUNS}/phase4_hdepth_k1_${dm}_s${s}/results_native.json" "hdepth_k1_${dm}_s${s}" \
      "${SCRIPTS}/phase4_huginn_depth.py" --train-depth-mode "${dm}" --mode k1_calibration --steps 1,2,4,8,16,32 --epochs 1,2 --seed "${s}" --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_hdepth_k1_${dm}_s${s}"
  done
  run_if_missing "${RUNS}/phase4_hdepth_k3_${dm}_s0/results_native.json" "hdepth_enron_${dm}_s0" \
    "${SCRIPTS}/phase4_huginn_depth.py" --train-depth-mode "${dm}" --mode k3_enron10k --steps 1,2,4,8,16,32 --epochs 3,5 --lr 2e-4 --seed 0 --save-lora --device "${DEVICE}" --out-dir "${RUNS}/phase4_hdepth_k3_${dm}_s0"
done

# Full fine-tuning control (Ouro-1.4B, Adafactor)
run_if_missing "${RUNS}/phase4_fft_k1_ouro-1.4b_s0/results_fft.json" "fft_k1_ouro14_s0" \
  "${SCRIPTS}/phase4_fft_ouro.py" --dataset k1 --epochs 1,2,3,4 --lr 5e-5 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_fft_k1_ouro-1.4b_s0"
run_if_missing "${RUNS}/phase4_fft_k3_enron10k_ouro-1.4b_s0/results_fft.json" "fft_enron_ouro14_s0" \
  "${SCRIPTS}/phase4_fft_ouro.py" --dataset enron --epochs 1,2,3,4,5 --lr 5e-5 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_fft_k3_enron10k_ouro-1.4b_s0"
run_if_missing "${RUNS}/phase4_fft_k3_enron10k_ouro-1.4b_lr1e-5_s0/results_fft.json" "fft_enron_ouro14_lr1e-5_s0" \
  "${SCRIPTS}/phase4_fft_ouro.py" --dataset enron --epochs 1,2,3 --lr 1e-5 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_fft_k3_enron10k_ouro-1.4b_lr1e-5_s0"

# ---------------------------------------------------------------------------
# 3. Training-time defenses (TOFU ExitKL, DenseRef, Enron/Ouro-2.6B ExitKL, Sender-level DP-SGD)
# ---------------------------------------------------------------------------
for w in 0 1 5; do
  run_if_missing "${RUNS}/phase2_kl_gate_reg_ouro-1.4b/results_expected_exit_gate1_kl${w}.json" "kl_gate_reg_tofu_ouro14_kl${w}" \
    "${SCRIPTS}/phase2_mia_defense.py" --mode kl_gate_reg --model ouro-1.4b --seed 0 --epochs 1,2 --kl-weight "${w}" --device "${DEVICE}" --out-dir "${RUNS}/phase2_kl_gate_reg_ouro-1.4b"
done

run_if_missing "${RUNS}/phase4_k3_enron_denseref_ouro-1.4b_s0/results_uniform_all_gate1_kl0.json" "denseref_enron_ouro14" \
  "${SCRIPTS}/phase4_dpsgd_exitkl.py" --mode dense_ref --dataset enron --model ouro-1.4b --unfreeze-gate 1 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron_denseref_ouro-1.4b_s0"
run_if_missing "${RUNS}/phase4_k3_enron_exitkl_ouro-1.4b_g1_kl5_s0/results_uniform_all_gate1_kl5.json" "exitkl_enron_ouro14_g1" \
  "${SCRIPTS}/phase4_dpsgd_exitkl.py" --mode exitkl --dataset enron --model ouro-1.4b --kl-weight 5 --unfreeze-gate 1 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron_exitkl_ouro-1.4b_g1_kl5_s0"
run_if_missing "${RUNS}/phase4_k1_denseref_ouro-2.6b_s0/results_uniform_all_gate1_kl0.json" "denseref_k1_ouro26" \
  "${SCRIPTS}/phase4_dpsgd_exitkl.py" --mode dense_ref --dataset k1 --model ouro-2.6b --unfreeze-gate 1 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_k1_denseref_ouro-2.6b_s0"
run_if_missing "${RUNS}/phase4_k1_exitkl_ouro-2.6b_g0_kl5_s0/results_uniform_all_gate0_kl5.json" "exitkl_k1_ouro26_g0" \
  "${SCRIPTS}/phase4_dpsgd_exitkl.py" --mode exitkl --dataset k1 --model ouro-2.6b --kl-weight 5 --unfreeze-gate 0 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_k1_exitkl_ouro-2.6b_g0_kl5_s0"

for eps in inf 8 4 2; do
  run_if_missing "${RUNS}/phase4_k3_enron_dpsgd_ouro-1.4b_eps${eps}_s0/results_dpsgd_eps${eps}.json" "dpsgd_enron_eps${eps}" \
    "${SCRIPTS}/phase4_dpsgd_exitkl.py" --mode dpsgd --dataset enron --model ouro-1.4b --target-eps "${eps}" --epochs 1,2,3,4,5 --seed 0 --device "${DEVICE}" --out-dir "${RUNS}/phase4_k3_enron_dpsgd_ouro-1.4b_eps${eps}_s0"
done

echo "[RQ1 ALL DONE]"
