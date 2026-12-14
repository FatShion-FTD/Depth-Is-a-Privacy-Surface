# Reproduction Guide

This guide maps every table, figure, pinned checkpoint, and script naming convention in *"Depth Is a Privacy Surface"* to its exact entrypoint in this repository.

## 1. Script Naming Glossary

Internal script prefixes reflect the sequential execution pipeline and preserve directory-name compatibility across downstream aggregators:

| Codebase Identifier | Paper Concept |
| :--- | :--- |
| `k1` / `k1_calibration` | **TOFU-Auth** (entity-disjoint fictitious author benchmark) |
| `k3` / `k3_enron10k` | **Enron** (entity-disjoint email sender benchmark) |
| `echr` | **ECHR** (entity-disjoint legal case benchmark via LexGLUE `ecthr_a`) |
| `E0` (`phase3_reeval_mia_cv.py`) | Entity-grouped StratifiedGroupKFold CV + cluster bootstrap + pre-FT DiD estimator |
| `phase1` / `phase2` / `phase3` | Seed-0 baseline runs, TOFU unlearning core, and E0 CV estimator |
| `phase4` | Multi-seed main grid, mechanism controls (FF, core-only, Huginn depth, FFT), DP-SGD/ExitKL, halting & ConfAIde |
| `phase5` | Extended audits: DiD sensitivity & nested CV, Tuned Lens FF controls, utility-matched unlearning, early-exit generation, cross-family dual-LLM judges |

## 2. Pinned Model Checkpoints

All looped checkpoints are pinned in `src/loop_privacy/config.py` (`PINNED_MODELS`), and automated judges are configured in `scripts/phase5_dual_llm_judge.py`:

| Role | Alias | HuggingFace Repository | Pinned Revision | Depth ($R$) | Tokenizer |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Looped (all-recurrent, learned halting) | `ouro-1.4b` | `ByteDance/Ouro-1.4B` | `574fa66cb8bf` | 4 | Included in repo |
| Looped (all-recurrent, learned halting) | `ouro-2.6b` | `ByteDance/Ouro-2.6B` | `1ed04250da1a` | 4 | Included in repo |
| Looped (halting / refusal) | `ouro-1.4b-thinking` | `ByteDance/Ouro-1.4B-Thinking` | `3aaa2224253a` | 4 | Included in repo |
| Looped (halting / refusal) | `ouro-2.6b-thinking` | `ByteDance/Ouro-2.6B-Thinking` | `f1edd81e7ac4` | 4 | Included in repo |
| Looped (encoder-core-decoder) | `huginn-0125` | `tomg-group-umd/huginn-0125` | `bb6621b65e90` | 32 | Included in repo |
| Looped (prelude-core-coda) | `parcae-1.3b` | `SandyResearch/parcae-1.3b` | `517f8e6add92` | 8 | `SandyResearch/parcae-tokenizer` (`6247b5d0592876b73660f34c2dd16c9db9e9045c`) |
| Looped (prelude-core-coda, KV-sharing) | `benice-1.3b` | `SandyResearch/benice-1.3b` | `3ad9e215adbd` | 8 | Included in repo (`tokenizer.json`) |
| Non-looped control | `smollm2-1.7b` | `HuggingFaceTB/SmolLM2-1.7B` | Hub default | 24 layers ($K \in \{4,8\}$) | Included in repo |
| Non-looped control | `olmo2-1b` | `allenai/OLMo-2-0425-1B` | Hub default | 16 layers ($K=4$) | Included in repo |
| Automated refusal judge (primary) | `qwen3guard` | `Qwen/Qwen3Guard-Gen-8B` | Hub default | - | Included in repo |
| Automated refusal/leak judge (primary) | `llama3` | `meta-llama/Meta-Llama-3-8B-Instruct` | Hub default (gated: requires `HF_TOKEN`) | - | Included in repo |
| Automated refusal judge (baseline) | `qwen25-7b` | `Qwen/Qwen2.5-7B-Instruct` | Hub default | - | Included in repo |

External dataset prerequisite: `reproduce/run_rq3_halting.sh` automatically clones `https://github.com/skywalker023/confaide.git` at commit `3174c63e689226189675a740b7bf9053f10bae50` into `${HF_DATASETS_CACHE}/confaide` to supply `benchmark/tier_3.txt`.

## 3. Paper Artifact to Script Mapping

Note: the generator script writes the three main-body tables as `tab1_rq1_main.tex` (Paper Table 1), `tab3_rq2_unlearning.tex` (Paper Table 2), and `tab4_rq3_halting.tex` (Paper Table 3), plus nine appendix table files (`tabA_*.tex`).

| Paper Artifact | Generated File(s) | Primary Entrypoint(s) | Aggregate Input JSON(s) |
| :--- | :--- | :--- | :--- |
| **Table 1 (RQ1 main)** | `outputs/latex/tables/tab1_rq1_main.tex` | `reproduce/run_rq1_auditing.sh`, `reproduce/run_cpu_analyses.sh` | `phase3_reeval_mia_cv/reeval_summary.json`, `phase4_reeval_mia_cv/reeval_summary.json`, `phase4_supplemental_audits/supplemental_audits.json` |
| **Figure 2 (RQ1 mechanisms)** | `outputs/figures/fig2_rq1_mechanism.pdf` | `scripts/phase4_feature_ablation.py`, `scripts/phase4_huginn_depth.py`, `scripts/phase4_core_matched.py`, `scripts/plot_phase4_acl_figures.py` | `phase4_feature_ablation_all/ablation_summary.json`, `phase4_reeval_mia_cv/reeval_summary.json` |
| **Figure 3 (RQ1 defenses)** | `outputs/figures/fig3_rq1_defense.pdf` | `scripts/phase4_dpsgd_exitkl.py`, `scripts/make_acl_tables.py`, `scripts/plot_phase4_acl_figures.py` | `reports/fig3_defense_points.json` |
| **Table 2 & Figure 4 (RQ2 unlearning)** | `outputs/latex/tables/tab3_rq2_unlearning.tex`, `outputs/figures/fig4_rq2_unlearning.pdf` | `reproduce/run_rq2_unlearning.sh`, `scripts/phase5_cpu_audits.py`, `scripts/plot_phase4_acl_figures.py` | `phase4_tofu_retrain_eval/retrain_eval_summary.json`, `phase5_cpu_audits/rq2_unlearning.json`, `phase5_unlearn_early_exit_gen/summary.json` |
| **Table 3 & Figure 5 (RQ3 halting/refusal)** | `outputs/latex/tables/tab4_rq3_halting.tex`, `outputs/figures/fig5_rq3_huginn_depth.pdf` | `reproduce/run_rq3_halting.sh`, `scripts/plot_phase4_acl_figures.py` | `phase4_halting_expanded/*/results.json`, `phase5_dual_llm_judge/judge_summary_v2.json` |
| **Appendix Tables (Appendices A-F)** | `outputs/latex/tables/tabA_*.tex` (9 files) | `scripts/phase5_cpu_audits.py`, `scripts/phase5_tuned_lens_ff.py`, `scripts/make_acl_tables.py` | `phase5_cpu_audits/summary.json`, `phase5_tuned_lens_ff/summary.json`, `phase5_dual_llm_judge/judge_summary_v2.json` |
| **Appendix Figure A1 (ROC curves)** | `outputs/figures/figA_enron_roc.pdf` | `scripts/plot_phase4_acl_figures.py --only figA` | Cached Enron/ECHR feature NPZs |

## 4. Hardware Budget and Recommended Execution Order

Every single-GPU stage fits within one 24 GB VRAM GPU in `bfloat16` (Huginn-0125 runs with `batch_size=1`; Ouro-1.4B full fine-tuning uses Adafactor).

| Stage | Command | Hardware | Approximate Wall-Clock |
| :--- | :--- | :--- | :--- |
| 0. Unit & smoke tests | `pytest -q tests/` | CPU | ~1 min |
| 1. Adapter parity check (optional) | `LOOP_PRIVACY_TEST_DEVICE=cuda:0 pytest -q -s tests/test_alignment.py tests/test_parcae_alignment.py` | 1x 24 GB GPU | ~5 min |
| 2. RQ1 auditing + controls + defenses | `DEVICE=cuda:0 bash reproduce/run_rq1_auditing.sh` | 1x 24 GB GPU | ~18-24 h (parallelizable across GPUs by model/seed) |
| 3. RQ2 unlearning + utility-matched + early-exit gen | `DEVICE=cuda:0 bash reproduce/run_rq2_unlearning.sh` | 1x 24 GB GPU | ~6-8 h |
| 4. RQ3 halting + Huginn sweep + ConfAIde + dual-LLM judges | `DEVICE=cuda:0 bash reproduce/run_rq3_halting.sh` | 1x 24 GB GPU | ~4-6 h |
| 5. CPU post-hoc audits | `bash reproduce/run_cpu_analyses.sh` | CPU (8-16 cores) | ~15-25 min |
| 6. Tables, value macros & PDF figures | `bash reproduce/build_tables_and_figures.sh` | CPU | < 1 min |

Outputs from Step 6 are written to `outputs/latex/numbers.tex`, `outputs/latex/tables/*.tex`, `outputs/figures/*.pdf`, and `reports/numbers_manifest.json`.

## 5. Running a Single Experiment

Every script supports standalone CLI invocation with `--help` and `--out-dir`. For example, to run one Enron auditing seed on Ouro-1.4B:

```bash
python scripts/phase1_mia_k123.py \
  --mode k3_enron10k --model ouro-1.4b --seed 0 \
  --epochs 3,5 --lr 2e-4 --batch-size 16 --save-lora \
  --device cuda:0 --out-dir ./cache/runs/phase1_k3_enron10k_ep35_ouro-1.4b
```

To run the Step-1 Halting Floor evaluation on Ouro-1.4B-Thinking:

```bash
python scripts/phase4_halting_expanded.py \
  --mode ouro_b1 --model ouro-1.4b-thinking \
  --thresholds 0.3,0.5,1.0 --device cuda:0 \
  --out-dir ./cache/runs/phase4_halting_expanded/ouro_b1_ouro-1.4b-thinking
```
