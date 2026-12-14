# Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models

Anonymous code release accompanying the submission *"Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models"*.

Looped language models scale test-time computation by iterating a weight-tied recurrent core across steps and decoding every iteration through a shared output head, with optional early exit on easier tokens. Because each loop step emits a native next-token distribution, recurrent depth forms an exposed privacy surface across membership auditing (RQ1), machine unlearning (RQ2), and inference-time refusal (RQ3).

This repository provides:
- **Virtual-unrolling model adapters** (`src/loop_privacy/models/`) for five looped models across three architectural families (Ouro-1.4B/2.6B, Huginn-0125, Parcae-1.3B, and BeNice-1.3B), exposing exact per-step readouts and hidden states with parity to native remote-code forwards.
- **Counterfactual multi-depth auditing (`LoopTrace`) and training-time defenses** (`scripts/phase1_mia_k123.py`, `scripts/phase2_mia_defense.py`, `scripts/phase3_reeval_mia_cv.py`, `scripts/phase4_*.py`, `scripts/phase5_cpu_audits.py`, `scripts/phase5_tuned_lens_ff.py`), including entity-disjoint cross-validation, matched-step pre-fine-tuning difference-in-differences (DiD), nested-CV regularization, Tuned Lens feed-forward controls, sender-level DP-SGD, and exit-gate regularization (ExitKL).
- **Step-wise unlearning audit and early-exit rebound evaluation** (`scripts/phase3_tofu_unlearning.py`, `scripts/phase4_unlearning_retrain_eval.py`, `scripts/phase5_unlearning_utility_matched.py`, `scripts/phase5_unlearn_early_exit_gen.py`, `src/loop_privacy/defenses/loopnull.py`), benchmarking final-step and all-step GradDiff/NPO and step-indexed linear erasure (LoopNull) against exact retraining under loose and utility-matched guards.
- **Inference-time depth control (`Step-1 Halting Floor`) and automated multi-LLM refusal evaluation** (`src/loop_privacy/defenses/halting_floor.py`, `scripts/phase4_halting_expanded.py`, `scripts/phase4_confaide_halting.py`, `scripts/phase5_dual_llm_judge.py`), enforcing exact token-level conditional routing invariants (I1-I3) evaluated with keyword rules and automated cross-family LLM judges (`Qwen3Guard-Gen-8B` and `Meta-Llama-3-8B-Instruct` as the primary unanimous ensemble; optional third judge supported via CLI).
- **End-to-end reproduction drivers and table/figure builders** (`reproduce/`, `scripts/make_acl_tables.py`, `scripts/plot_phase4_acl_figures.py`). Shared helper modules (`phase0_pilot_*`, `phase1_3d_circuits.py`, `phase1_think_leakage.py`, `phase2_common.py`, `phase2_halting_floor.py`) provide chat templates, feature extractors, and halting utilities imported by the main experiment scripts.

## Repository Layout

```text
depth-privacy-surface/
├── README.md
├── REPRODUCE.md                 # Exact Table/Figure-to-script reproduction guide & glossary
├── LICENSE                      # MIT License (Anonymous Authors)
├── pyproject.toml
├── requirements.txt
├── src/loop_privacy/
│   ├── config.py                # Centralized cache paths and pinned HF model revisions
│   ├── data/benchmarks.py       # Entity-disjoint TOFU-Auth, Enron, ECHR, refusal & ConfAIde loaders
│   ├── models/                  # Virtual-unrolling adapters (Ouro, Huginn, Parcae/BeNice)
│   ├── defenses/                # Step-1 Halting Floor, Ouro exit policy, LoopNull linear eraser
│   ├── probing/linear_probe.py  # Cross-validated hidden-state linear probes
│   └── utils/eval_metrics.py    # MIA metrics, paired cluster bootstrap, refusal & fluency helpers
├── scripts/                     # Experiment, evaluation, and table/figure scripts
├── reproduce/                   # Portable shell entrypoints organized by RQ1 / RQ2 / RQ3 / CPU / Tables
└── tests/                       # CPU unit & smoke tests plus GPU adapter alignment tests
```

## Installation

Python 3.11+ and PyTorch 2.4-2.6 (tested on Python 3.11, PyTorch 2.6.0, Transformers 4.54.1) are recommended.

```bash
conda create -n depth-privacy python=3.11 -y
conda activate depth-privacy

pip install -r requirements.txt
pip install -e ".[dev]"
```

To run the **Parcae-1.3B** and **BeNice-1.3B** adapters, install the upstream Parcae reference implementation pinned to the tested commit:

```bash
pip install "git+https://github.com/sandyresearch/parcae.git@4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062"
```

Set `LOOP_PRIVACY_CACHE_ROOT` to store HuggingFace weights, datasets, and experiment outputs in a chosen directory (defaults to `./cache` inside the repository):

```bash
export LOOP_PRIVACY_CACHE_ROOT=/path/to/cache
```

For RQ3 automated LLM judging with `meta-llama/Meta-Llama-3-8B-Instruct` (a gated HuggingFace repository), accept the upstream model license and export `HF_TOKEN` before running `reproduce/run_rq3_halting.sh`.

## Quick Verification (CPU Only)

Run the full CPU unit and release smoke test suite (~1 min; GPU adapter alignment tests skip automatically when CUDA is unavailable):

```bash
pytest -q tests/
```

The CPU suite verifies:
- Bytecode compilation, clean import, and `--help` CLI execution for every script in `scripts/`.
- Closed internal import graph, bash syntax, and CLI flag validity of every command in `reproduce/*.sh`.
- Exact source-patch anchor integrity for utility-matched unlearning (`phase5_unlearning_utility_matched.py`).
- End-to-end synthetic `LoopTrace`, matched-step pre-fine-tuning DiD, and `robust`/`n.s.` verdict logic.
- Exact `Step-1 Halting Floor` invariants (I1-I3) and `LoopNull` idempotent low-rank projection closures (`tests/test_defenses.py`).
- Statistical metrics (`clopper_pearson`, exact McNemar, `bootstrap_auc_diff_ci`, `tpr_at_fpr`, `is_refusal`, `strip_thinking_tags`, `check_fluency`).

On a GPU machine with downloaded checkpoints, run adapter-to-native forward parity tests:

```bash
LOOP_PRIVACY_TEST_DEVICE=cuda:0 pytest -q -s tests/test_alignment.py tests/test_parcae_alignment.py
```

## Reproducing Paper Experiments

All reproduction scripts live in `reproduce/` and skip completed runs automatically via output markers:

```bash
# 1. RQ1: Multi-depth membership auditing, controls (non-looped, core-only, Huginn depth, FFT), DP-SGD & ExitKL
DEVICE=cuda:0 bash reproduce/run_rq1_auditing.sh

# 2. RQ2: Step-wise TOFU unlearning vs. exact retraining (loose & utility-matched) and early-exit generation
DEVICE=cuda:0 bash reproduce/run_rq2_unlearning.sh

# 3. RQ3: Fixed-depth refusal sweeps (Huginn), Ouro Halting Floor, ConfAIde Tier-3, and dual-LLM judges
DEVICE=cuda:0 bash reproduce/run_rq3_halting.sh

# 4. CPU post-hoc audits (entity-grouped CV, DiD sensitivity, nested-CV C, feature ablations, RQ2 summaries)
bash reproduce/run_cpu_analyses.sh

# 5. Build all LaTeX tables, value macros, and vector PDF figures (Figures 2-5 and Appendix Fig. A1)
bash reproduce/build_tables_and_figures.sh
```

See [REPRODUCE.md](REPRODUCE.md) for the exact table/figure mapping, pinned model revisions, dataset sources, hardware/runtime estimates, and script naming glossary.

## Data and Ethics Note

HuggingFace datasets (`locuslab/TOFU`, `LLM-PBE/enron-email`, `coastalcph/lex_glue`, `LibrAI/do-not-answer`, `Paul/XSTest`, and `JailbreakBench/JBB-Behaviors`) download automatically at runtime via `datasets`, and `reproduce/run_rq3_halting.sh` clones the public ConfAIde benchmark (`tier_3.txt`) from its pinned upstream repository. This release contains source code only and distributes zero private email excerpts, memorized personal strings, or raw model checkpoints.

## Citation

```bibtex
@inproceedings{anonymous2026depthprivacy,
  title     = {Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models},
  author    = {Anonymous Authors},
  booktitle = {Under Review},
  year      = {2026}
}
```
