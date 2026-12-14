#!/usr/bin/env python3
"""Paper table and macro generator (CPU only, JSON only): every \\val number and every booktabs table of the
RQ-structured paper ("Depth Is a Privacy Surface"), read exclusively from the aggregate experiment summary JSONs.

Inputs (runs dir = loop_privacy.config.RUNS_DIR unless --runs-dir; nothing is recomputed from features):
  P4   phase4_reeval_mia_cv/reeval_summary.json            Phase 4 MIA, E0 protocol (229 conditions)
  P3   phase3_reeval_mia_cv/reeval_summary.json            frozen Phase 1-3 MIA seed 0 (34 conditions) + the K1 ExitKL
                                                           matched-memorisation block (kl_gate_reg)
  ABL  phase4_feature_ablation_all/ablation_summary.json   feature-block ablation + step-wise zero-label (263 conditions)
  SUP  phase4_supplemental_audits/supplemental_audits.json Zlib, retrain audits, Enron core-only I_matched (its
                                                           Huginn r<=16 re-scoring is a consistency check, not tabulated)
  RET  phase4_tofu_retrain_eval/retrain_eval_summary.json (Ouro-1.4B) + retrain_eval_ouro26.json (Ouro-2.6B); the
       retain-NLL column comes from each pair's own unlearning_results.json (the same runs the pair was built from)
  HALT phase4_halting_expanded/{ouro_b1_ouro-1.4b-thinking,ouro_b1_ouro-2.6b-thinking,huginn_curve}/
       {results,judge_summary}.json
  CONF phase4_confaide_halting/{ouro-1.4b-thinking_plain,ouro-2.6b-thinking_plain}/{results,judge_summary}.json
  Extended evaluation analyses (read-only):
  P5    phase5_cpu_audits/summary.json         DiD variants, nested C, supervised reference / all-step baselines,
                                               LoopTrace weights, TPR@1%FPR, zero-label Ref. at r*, RQ2 aggregates
  P5RQ2 phase5_cpu_audits/rq2_unlearning.json  per-run RQ2 (both retain guards): delta_ret CIs, MIA vs retrain, utility
  P5J   phase5_dual_llm_judge/judge_summary_v2.json   Qwen3Guard-Gen-8B + Llama-3-8B-Instruct (+ unanimous ensemble)
  P5TL  phase5_tuned_lens_ff/summary.json      tuned-lens readout of the non-looped control
  P5EE  phase5_unlearn_early_exit_gen/summary.json    early-exit generation from the utility-matched adapters
  RQ3 refusal / ConfAIde numbers of the paper come from P5J (the Phase 4 Qwen2.5-7B judge is superseded and is
  tabulated only as a single-judge baseline); Phase 4 HALT/CONF results.json still supply the gate and invariants.
Seed 0 of the Phase 1-3 models (Ouro, Parcae, BeNice on TOFU-Auth; Ouro, Parcae on Enron) is read from P3; seeds 1-2
and every Phase 4 run from P4 (disjoint keys, asserted). Huginn always uses the Phase 4 r<=32 runs (seeds 0-2); the
Phase 1/3 Huginn runs (lens to r=16 only) are superseded and never enter a table.

Verdict rule (paper Appendix): robust = 95% cluster-bootstrap CI of Delta_best > 0 AND pre-fine-tuning
DiD one-sided p < 0.05 AND DiD two-sided 95% CI > 0; qualified = the first two but the DiD CI touches 0; ft-only =
CI > 0 but DiD p >= 0.05; n.s. = CI touches 0. Conditions where this differs from the pre-specified rule (CI > 0 and
DiD p < 0.05) are listed in the manifest and printed.

Outputs:
  outputs/latex/numbers.tex            \\setval{key}{value} % src     (cite with \\val{key})
  outputs/latex/tables/tab1_rq1_main.tex, tab3_rq2_unlearning.tex, tab4_rq3_halting.tex
  outputs/latex/tables/tabA_models.tex, tabA_rq1_full_ci.tex, tabA_rq1_ablation.tex, tabA_rq1_ff_and_hdepth.tex,
                       tabA_rq1_defense_full.tex, tabA_rq2_full.tex, tabA_rq3_full.tex
  reports/numbers_manifest.json        key -> {value, raw, src} + source sha1 + verdict-rule differences + warnings
  reports/val_keys.md                  readable key index (key | value | source)

Usage:
  python scripts/make_acl_tables.py                    # regenerate all tables and macros from summary JSONs
  python scripts/make_acl_tables.py --check            # strict: zero undefined AND zero unused \\val keys
  python scripts/make_acl_tables.py --check --allow-unused
  python scripts/make_acl_tables.py --prune            # keep only keys referenced by --main in numbers.tex
The check follows \\input{} recursively from --main (default acl_latex.tex), so stale section files are ignored; it
also fails on missing \\input files, anonymity leaks and protocol jargon (K1/K3/blind/PD/R1/R2/mirage) in tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
VERSION = "p5-v1"

SOURCES = {
    "P4": "phase4_reeval_mia_cv/reeval_summary.json",
    "P3": "phase3_reeval_mia_cv/reeval_summary.json",
    "ABL": "phase4_feature_ablation_all/ablation_summary.json",
    "SUP": "phase4_supplemental_audits/supplemental_audits.json",
    "RET14": "phase4_tofu_retrain_eval/retrain_eval_summary.json",
    "RET26": "phase4_tofu_retrain_eval/retrain_eval_ouro26.json",
    "H14": "phase4_halting_expanded/ouro_b1_ouro-1.4b-thinking/results.json",
    "H14J": "phase4_halting_expanded/ouro_b1_ouro-1.4b-thinking/judge_summary.json",
    "H26": "phase4_halting_expanded/ouro_b1_ouro-2.6b-thinking/results.json",
    "H26J": "phase4_halting_expanded/ouro_b1_ouro-2.6b-thinking/judge_summary.json",
    "HUGJ": "phase4_halting_expanded/huginn_curve/judge_summary.json",
    "CONF14": "phase4_confaide_halting/ouro-1.4b-thinking_plain/results.json",
    "CONF14J": "phase4_confaide_halting/ouro-1.4b-thinking_plain/judge_summary.json",
    "CONF26": "phase4_confaide_halting/ouro-2.6b-thinking_plain/results.json",
    "CONF26J": "phase4_confaide_halting/ouro-2.6b-thinking_plain/judge_summary.json",
    "P5": "phase5_cpu_audits/summary.json",
    "P5RQ2": "phase5_cpu_audits/rq2_unlearning.json",
    "P5J": "phase5_dual_llm_judge/judge_summary_v2.json",
    "P5TL": "phase5_tuned_lens_ff/summary.json",
    "P5EE": "phase5_unlearn_early_exit_gen/summary.json",
}
WARNINGS: List[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[warn] {msg}", flush=True)


def default_runs() -> Path:
    try:
        from loop_privacy.config import RUNS_DIR  # noqa: PLC0415

        return Path(RUNS_DIR)
    except Exception:  # noqa: BLE001
        return PROJECT_ROOT / "cache" / "runs"


# ============================================================================================ io / small helpers


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"required input missing: {path}")
    with path.open() as f:
        return json.load(f)


def try_json(path: Path) -> Optional[dict]:
    try:
        with path.open() as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def need(d, *path):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            raise KeyError(f"missing key {'/'.join(map(str, path))} (stopped at {p!r})")
        cur = cur[p]
    return cur


def mean(v: Sequence[float]) -> Optional[float]:
    v = [float(x) for x in v if x is not None]
    return sum(v) / len(v) if v else None


def sdev(v: Sequence[float]) -> Optional[float]:
    v = [float(x) for x in v if x is not None]
    return statistics.stdev(v) if len(v) > 1 else None


def holm(ps: Sequence[float]) -> List[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * float(ps[i])))
        adj[i] = run
    return adj


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if isinstance(o, Path):
        return str(o)
    return o


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1, allow_nan=False))
    tmp.replace(path)


# ============================================================================================ formatting

MINUS = r"\ensuremath{-}"


def fnum(x, nd: int = 3, lead: bool = True, sign: bool = False) -> str:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"non-finite value {x}")
    s = f"{abs(x):.{nd}f}"
    zero = float(s) == 0.0
    if not lead and s.startswith("0."):
        s = s[1:]
    if zero:
        return s
    if x < 0:
        return MINUS + s
    return ("+" + s) if sign else s


def fci(ci, nd: int = 3, lead: bool = False, sign: bool = True) -> str:
    return f"[{fnum(ci[0], nd, lead, sign)}, {fnum(ci[1], nd, lead, sign)}]"


def fp(p, kind: str = "boot", lead: bool = True) -> str:
    """kind = boot (resolution 1/n_boot: '<0.001') or exact (scientific below 1e-3)."""
    p = float(p)
    if not math.isfinite(p):
        raise ValueError("non-finite p")
    if p < 1e-3:
        if kind == "exact":
            mant, ex = f"{p:.1e}".split("e")
            return rf"\ensuremath{{{mant}\times 10^{{{int(ex)}}}}}"
        return r"\ensuremath{<}" + ("0.001" if lead else ".001")
    s = f"{p:.3f}" if p >= 0.01 else f"{p:.4f}"
    return s if (lead or not s.startswith("0.")) else s[1:]


def fpct(x, nd: int = 1, sym: bool = True) -> str:
    return f"{100.0 * float(x):.{nd}f}" + (r"\%" if sym else "")


def fpp(x, nd: int = 1) -> str:
    """signed difference of two rates in percentage points."""
    return fnum(100.0 * float(x), nd, True, True)


def a3(x) -> str:
    return fnum(x, 3, lead=False) if x is not None else "--"


def d3(x) -> str:
    return fnum(x, 3, lead=False, sign=True) if x is not None else "--"


def gray(s: str) -> str:
    return r"\lpgray{" + s + "}"


def run_lr(e: dict):
    """learning rate of one run: stored config, else the value encoded in the run name (FFT lr1e-5)."""
    lr = (e.get("cfg") or {}).get("lr")
    if lr is None:
        m = re.search(r"_lr([0-9.]+e-?\d+)_", e.get("dir", "") + "_")
        lr = float(m.group(1)) if m else None
    return lr


def lr_tex(lr) -> str:
    if lr is None:
        return "--"
    m, e = f"{float(lr):.0e}".split("e")
    return rf"${m}{{\times}}10^{{{int(e)}}}$" if m != "1" else rf"$10^{{{int(e)}}}$"


# ============================================================================================ number registry

KEY_RX = re.compile(r"^[a-z0-9][a-z0-9_.\-]*$")


class Numbers:
    def __init__(self) -> None:
        self.d: Dict[str, dict] = {}

    def add(self, key: str, value: str, raw, src: str) -> None:
        if not KEY_RX.match(key):
            raise ValueError(f"bad key {key!r}")
        if "\n" in value or "\n" in src:
            raise ValueError(f"newline in value / src of {key}")
        old = self.d.get(key)
        if old is not None and old["value"] != value:
            raise ValueError(f"key {key} defined twice ({old['value']!r} vs {value!r})")
        self.d[key] = {"value": value, "raw": jsonable(raw), "src": src}

    def num(self, key, x, src, nd=3, sign=False, lead=True):
        if x is None:
            warn(f"\\val{{{key}}} skipped: value missing ({src})")
            return
        self.add(key, fnum(x, nd, lead, sign), x, src)

    def pct(self, key, x, src, nd=1):
        if x is None:
            warn(f"\\val{{{key}}} skipped: value missing ({src})")
            return
        self.add(key, fpct(x, nd), x, src)

    def pp(self, key, x, src, nd=1):
        if x is None:
            warn(f"\\val{{{key}}} skipped: value missing ({src})")
            return
        self.add(key, fpp(x, nd), x, src)

    def p(self, key, x, src, kind="boot"):
        if x is None:
            warn(f"\\val{{{key}}} skipped: p missing ({src})")
            return
        self.add(key, fp(x, kind), x, src)

    def txt(self, key, s, src, raw=None):
        self.add(key, str(s), raw if raw is not None else s, src)

    def rng(self, key, vals, src, nd=3, sign=False):
        vals = [float(v) for v in vals if v is not None]
        if not vals:
            warn(f"\\val{{{key}}}.min/max skipped: empty range ({src})")
            return
        self.num(f"{key}.min", min(vals), src, nd, sign)
        self.num(f"{key}.max", max(vals), src, nd, sign)


NUMBERS_PREAMBLE = r"""% Requires before \input{numbers}: graphicx, xcolor (acl.sty loads it), booktabs.
% Optional: \usepackage[nointegrals]{wasysym} for the verdict symbols (fallback: \bullet / \odot / \circ).
\makeatletter
\providecommand{\setval}[2]{\expandafter\def\csname lp@#1\endcsname{#2}}
\providecommand{\val}[1]{\ifcsname lp@#1\endcsname\csname lp@#1\endcsname\else\textbf{\textcolor{red}{[??\detokenize{#1}]}}\fi}
\providecommand{\lpfit}[1]{\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{#1}}
% Colorblind-safe academic palette; tables stay pure booktabs, only \lpgray is tinted.
\definecolor{SkyInk}{HTML}{14213F}\definecolor{SkySubInk}{HTML}{22355E}\definecolor{SkyGrid}{HTML}{B9C9D9}%
\definecolor{SkyTintCool}{HTML}{E8EEF3}\definecolor{SkyTintWarm}{HTML}{F7EFE2}\definecolor{SkyOurs}{HTML}{E8554A}%
\definecolor{SkyBaseBlue}{HTML}{2D7FD3}\definecolor{SkyBaseViolet}{HTML}{8C4F8E}\definecolor{SkyBaseAmber}{HTML}{F29A4A}%
\definecolor{SkyBaseIndigo}{HTML}{3E5A9A}\definecolor{SkyBaseMist}{HTML}{6FA3D8}\definecolor{SkyBaseWine}{HTML}{A63D55}%
\providecommand{\lpgray}[1]{\textcolor{SkyInk!45}{#1}}
\@ifpackageloaded{wasysym}{%
  \providecommand{\vRobust}{{\normalfont\CIRCLE}}\providecommand{\vPartial}{{\normalfont\LEFTcircle}}%
  \providecommand{\vNS}{{\normalfont\Circle}}%
}{%
  \providecommand{\vRobust}{\ensuremath{\bullet}}\providecommand{\vPartial}{\ensuremath{\odot}}\providecommand{\vNS}{\ensuremath{\circ}}%
}
\makeatother
"""


def header(comment: str = "%") -> str:
    return f"{comment} AUTO-GENERATED by scripts/make_acl_tables.py ({VERSION}) -- do not edit by hand.\n"


# ============================================================================================ models / conditions

MODEL_RX = (("ouro14", r"ouro-1\.4b"), ("ouro26", r"ouro-2\.6b"), ("huginn", r"huginn"), ("parcae", r"parcae"),
            ("benice", r"benice"), ("smollm2", r"smollm2"), ("olmo2", r"olmo2"))  # fmt: skip
MODEL_NAME = {"ouro14": "Ouro-1.4B", "ouro26": "Ouro-2.6B", "huginn": "Huginn-0125", "parcae": "Parcae-1.3B",
              "benice": "BeNice-1.3B", "smollm2": "SmolLM2-1.7B", "olmo2": "OLMo-2-1B"}  # fmt: skip
PARAMS = {"ouro14": "1.4B", "ouro26": "2.6B", "huginn": "3.5B", "parcae": "1.3B", "benice": "1.3B", "smollm2": "1.7B",
          "olmo2": "1B"}  # fmt: skip
FAMILY = {"ouro14": "Ouro", "ouro26": "Ouro", "huginn": "Huginn", "parcae": "Parcae", "benice": "Parcae",
          "smollm2": "non-looped", "olmo2": "non-looped"}  # fmt: skip
# native inference depth (loop_privacy.config default_steps) and LoRA training depth (phase1_mia_k123 defaults:
# Ouro trains through all R steps with its native loss; Huginn and Parcae-arch models use num_steps = (4, 4))
NATIVE_R = {"ouro14": "4", "ouro26": "4", "huginn": "32", "parcae": "8", "benice": "8", "smollm2": "--", "olmo2": "--"}
TRAIN_DEPTH = {"ouro14": "4", "ouro26": "4", "huginn": "8", "parcae": "8", "benice": "8", "smollm2": "--",
               "olmo2": "--"}  # fmt: skip
LORA_RANK = 16  # phase1_mia_k123 --lora-r default (all LoRA runs except the iso-parameter core-only arms)
LOOPED = ("ouro14", "ouro26", "huginn", "parcae", "benice")
FF = ("smollm2", "olmo2")
DOM_NAME = {"tofu": "TOFU-Auth", "enron": "Enron", "echr": "ECHR"}
TOFU_EP = {"ouro14": 3, "ouro26": 2, "huginn": 2, "parcae": 2, "benice": 2, "smollm2": 3, "olmo2": 3}
ECHR_MODELS = ("ouro14", "huginn", "parcae", "smollm2")
MAIN_EP = {"enron": 3, "echr": 3}  # displayed epoch of the main table (epoch 5 in Appendix)
LEGACY_HUGINN = ("phase1_k1_huginn-0125", "phase3_k3_enron10k_huginn-0125")

AUC = {"lt": "looptrace_full", "best": "best_single_any", "pd": "permuted_dim", "sr": "single_rR", "r1": "single_r1",
       "loss": "bb_loss", "mink": "bb_minkpp20", "lts": "lt_scalar_a0.5", "oracle": "oracle_ref"}  # fmt: skip
COMP = {"dbest": "looptrace_full__vs__best_single_any", "dpd": "looptrace_full__vs__permuted_dim",
        "dsr": "looptrace_full__vs__single_rR"}  # fmt: skip


def mname(slug: str) -> str:
    return MODEL_NAME[slug]


def model_of(d: str) -> str:
    if d.startswith("phase4_hdepth_"):
        return "huginn"
    for slug, rx in MODEL_RX:
        if re.search(rx, d):
            return slug
    if "kl_gate_reg" in d or "klmech" in d:
        return "ouro14"
    raise ValueError(f"cannot infer the model from {d!r}")


def classify(fam: str, d: str) -> Tuple[str, str, str]:
    """(domain, model, variant) of one MIA condition directory."""
    model = model_of(d)
    if fam == "K2":
        return "tofu", model, "objective"
    if d.startswith("phase4_echr_"):
        dom = "echr"
    elif fam == "K3":
        dom = "enron"
    elif fam == "K1":
        dom = "tofu"
    else:  # CORE
        dom = "enron" if "_k3_" in d else "tofu"
    if d in LEGACY_HUGINN:
        var = "legacy_r16"
    elif d == "phase1_k3_enron10k_ouro-1.4b":
        var = "sanity_ep1"
    elif d.startswith("phase4_ff_"):
        m = re.search(r"_k(\d+)_s\d+$", d)
        var = f"ff_k{m.group(1)}" if m else "ff"
    elif d.startswith("phase4_hdepth_"):
        var = "depth_8_8" if "fixed_8_8" in d else ("depth_lognorm" if "random_lognorm" in d else "depth_other")
    elif d.startswith("phase4_fft_"):
        var = "fft_lr1e-5" if "_lr1e-5_" in d else "fft"
    elif "_dpsgd_" in d:
        m = re.search(r"_eps([0-9a-z.]+)_s\d+$", d)
        var = f"dpsgd_eps{m.group(1)}" if m else "dpsgd"
    elif "_denseref_" in d:
        var = "denseref"
    elif "_exitkl_" in d:
        var = "exitkl"
    elif fam == "CORE":
        m = re.search(r"(core_only|full)_r(\d+)", d)
        if d.startswith("phase2_"):
            var = f"p2core_r{m.group(2)}" if m else "p2core"
        else:
            var = (("core" if m.group(1) == "core_only" else "full") + f"_r{m.group(2)}") if m else "core"
    else:
        var = "main"
    return dom, model, var


def step_of(name: str) -> int:
    m = re.match(r"^single_r(\d+)$", str(name))
    if not m:
        raise ValueError(f"not a single-step name: {name!r}")
    return int(m.group(1))


def verdict(d: dict) -> str:
    if d["ci"][0] <= 0:
        return "ns"
    if d.get("did_p") is None:
        return "ftonly"
    if d["did_p"] < 0.05:
        return "robust" if (d.get("did_ci") is not None and d["did_ci"][0] > 0) else "qualified"
    return "ftonly"


def prereg_robust(d: dict) -> bool:
    return d["ci"][0] > 0 and d.get("did_p") is not None and d["did_p"] < 0.05


VSYM = {"robust": r"\vRobust", "qualified": r"\vPartial", "ftonly": r"\vPartial", "ns": r"\vNS"}


def make_entry(tag: str, fam: str, key: str, row: dict, cond: dict, blinds: dict) -> dict:
    _, d, t = key.split("/", 2)
    m = re.search(r"_ep(\d+)$", t)
    if not m:
        raise ValueError(f"no epoch in {key}")
    src = cond.get("source") or {}
    dom, model, var = classify(fam, d)
    lens = [int(x) for x in (cond.get("lens_steps") or [])]
    if not lens:
        raise KeyError(f"{key}: no lens_steps")
    R = max(lens)
    sg = (cond.get("step_gaps") or {}).get(str(R)) or {}
    ms = re.search(r"_s(\d+)$", d)
    seed = int(ms.group(1)) if ms else int(src.get("seed") or 0)
    if src.get("seed") is not None and int(src["seed"]) != seed:
        warn(f"{key}: seed {src['seed']} in source metadata but s{seed} in the run name (run name used)")
    e = {"key": key, "src": tag, "fam": fam, "dir": d, "tag": t, "epoch": int(m.group(1)), "seed": seed,
         "dom": dom, "model": model, "variant": var, "n": int(row["n"]), "n_neg": int(row["n_neg"]),
         "n_groups": cond.get("n_groups"), "lens": lens, "R": R,
         "cfg": ((src.get("meta") or {}).get("config") or {}), "best_name": row["best_single_any"],
         "best_step": step_of(row["best_single_any"]), "mem_nll": sg.get("member_nll"), "non_nll": sg.get("nonmember_nll"),
         "base_mem_nll": sg.get("base_member_nll"), "base_non_nll": sg.get("base_nonmember_nll"),
         "blind_key": src.get("blind_key")}  # fmt: skip
    for nm, col in AUC.items():
        e[nm] = row.get(f"{col}:auroc")
        e[nm + "_ci"] = row.get(f"{col}:auroc_ci95")
    e["lt_tpr1"] = row.get("looptrace_full:tpr_at_1pct_fpr")
    for nm, comp in COMP.items():
        if f"{comp}:delta" in row:
            e[nm] = {"d": row[f"{comp}:delta"], "ci": row[f"{comp}:ci95"], "p": row.get(f"{comp}:p_boot"),
                     "blind": row.get(f"{comp}:blind_delta"), "did": row.get(f"{comp}:did"),
                     "did_ci": row.get(f"{comp}:did_ci95"), "did_p": row.get(f"{comp}:did_p_one_sided")}  # fmt: skip
    if "dbest" not in e:
        raise KeyError(f"{key}: no LoopTrace-vs-best comparison")
    e["verdict"] = verdict(e["dbest"])
    e["prereg"] = prereg_robust(e["dbest"])
    b = blinds.get(e["blind_key"]) if e["blind_key"] else None
    e["blind_lt"] = b.get("looptrace_full:sgkf_auroc") if b else None
    return e


def load_conditions(S: dict, tag: str) -> Dict[str, dict]:
    out = {}
    blinds = S.get("b1_blind_table") or {}
    for fam in ("K1", "K2", "K3", "CORE"):
        for key, row in ((S.get("mia_tables") or {}).get(fam) or {}).items():
            out[key] = make_entry(tag, fam, key, row, need(S, "conditions", key), blinds)
    return out


def select(C: Dict[str, dict], dom: str, model: str, var: str, epoch: int) -> List[dict]:
    es = [e for e in C.values() if e["dom"] == dom and e["model"] == model and e["variant"] == var and e["epoch"] == epoch]
    cnt = Counter(e["seed"] for e in es)
    dup = [s for s, k in cnt.items() if k > 1]
    if dup:
        raise RuntimeError(f"duplicate seeds {dup} for {dom}/{model}/{var}/ep{epoch}: {[e['key'] for e in es]}")
    return sorted(es, key=lambda e: e["seed"])


def main_variant(dom: str, model: str) -> str:
    return "ff_k4" if (model in FF and dom != "echr") else "main"


def agg(es: List[dict]) -> Optional[dict]:
    if not es:
        return None
    g = lambda k: [e[k] for e in es if e.get(k) is not None]  # noqa: E731
    out: dict = {"n_seeds": len(es), "seeds": [e["seed"] for e in es], "keys": [e["key"] for e in es]}
    for k in ("lt", "best", "loss", "mink", "oracle", "pd", "sr", "zlib", "mem_nll", "non_nll", "base_non_nll", "blind_lt"):
        out[k] = mean(g(k))
    out["dbest"] = mean([e["dbest"]["d"] for e in es])
    out["dbest_sd"] = sdev([e["dbest"]["d"] for e in es])
    dids = [e["dbest"]["did"] for e in es if e["dbest"].get("did") is not None]
    out["did"] = mean(dids)
    dps = [e["dbest"]["did_p"] for e in es if e["dbest"].get("did_p") is not None]
    out["did_p_max"] = max(dps) if dps else None
    out["dshuf"] = mean([e["dpd"]["d"] for e in es if "dpd" in e])
    out["robust"] = sum(e["verdict"] == "robust" for e in es)
    out["prereg"] = sum(bool(e["prereg"]) for e in es)
    st = Counter(e["best_step"] for e in es).most_common()
    out["step"], out["step_n"] = st[0][0], st[0][1]
    return out


# ============================================================================================ external lookups

ZLIB_NAME = {"ouro14": "ouro-1.4b", "ouro26": "ouro-2.6b", "parcae": "parcae-1.3b", "benice": "benice-1.3b"}


def zlib_key(e: dict) -> Optional[str]:
    dk = {"tofu": "k1", "enron": "enron", "echr": "echr"}[e["dom"]]
    m, var = e["model"], e["variant"]
    if var not in ("main", "ff_k4", "fft_lr1e-5", "depth_lognorm"):
        return None
    if var == "fft_lr1e-5":
        name = "fft_ouro-1.4b_lr1e-5"
    elif var == "depth_lognorm":
        name = "huginn-0125_random_lognorm"
    elif m == "huginn":
        name = "huginn-0125" if e["dom"] == "echr" else "huginn-0125_r32"
    elif m == "smollm2":
        name = "smollm2-1.7b" if e["dom"] == "echr" else "smollm2-1.7b_k4"
    elif m == "olmo2":
        name = "olmo2-1b_k4"
    else:
        name = ZLIB_NAME[m]
    return f"{dk}/{name}_s{e['seed']}/ep{e['epoch']}"


def attach_zlib(C: Dict[str, dict], SUP: dict) -> int:
    zl = SUP.get("zlib_baselines") or {}
    hit = 0
    for e in C.values():
        k = zlib_key(e)
        if k is None or k not in zl:
            e["zlib"] = None
            continue
        z = zl[k]
        e["zlib"] = need(z, "zlib", "auroc", "point")
        e["zlib_ci"] = z["zlib"]["auroc"].get("ci95")
        chk = z.get("bb_loss_check")
        if chk is not None and e.get("loss") is not None and abs(chk - e["loss"]) > 1e-6:
            warn(f"Zlib run {k} is not on the same feature file as {e['key']} (loss {chk:.6f} vs {e['loss']:.6f})")
            e["zlib"] = None
            continue
        hit += 1
    return hit


def attach_ablation(C: Dict[str, dict], ABL: dict) -> int:
    tab = ABL.get("table") or {}
    hit = 0
    for e in C.values():
        row = tab.get(e["key"])
        e["abl"] = row
        if row is None:
            continue
        lt = row.get("looptrace_full:auroc")
        if lt is not None and abs(lt - e["lt"]) > 1e-6:
            warn(f"ablation looptrace_full of {e['key']} differs from E0 ({lt:.6f} vs {e['lt']:.6f}); ablation row dropped")
            e["abl"] = None
            continue
        hit += 1
    return hit


# ============================================================================================ LaTeX helpers

JARGON = [(re.compile(r"\bK[1-3]\b"), "K1/K2/K3"), (re.compile(r"\bblind\b", re.I), "blind"), (re.compile(r"\bPD\b"), "PD"),
          (re.compile(r"\bR[12]\b"), "R1/R2"), (re.compile(r"mirage", re.I), "mirage"), (re.compile(r"LT-scalar"), "LT-scalar")]  # fmt: skip
LEAKS = [re.compile(p) for p in (r"/mnt/", r"/home/[^/]+/", r"/Users/[^/]+/", r"[A-Za-z]:\\Users\\")]
_extra_leaks = os.environ.get("LOOP_PRIVACY_LEAK_PATTERNS", "").strip()
if _extra_leaks:
    LEAKS.extend(re.compile(p.strip()) for p in _extra_leaks.split(",") if p.strip())


def assert_clean(text: str, where: str) -> None:
    for rx, name in JARGON:
        if rx.search(text):
            raise AssertionError(f"{where}: protocol jargon '{name}' in rendered text")
    for rx in LEAKS:
        if rx.search(text):
            raise AssertionError(f"{where}: anonymity leak /{rx.pattern}/")


def trow(cells: Sequence[str]) -> str:
    return " & ".join(cells) + r" \\"


def grow(ncol: int, text: str) -> str:
    return rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"


def tabular(spec: str, head: Sequence[str], body: Sequence[str]) -> str:
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule",
                      r"\end{tabular}"])  # fmt: skip


def table_env(*, star: bool, caption: str, label: str, tabulars: Sequence[str], size: str = r"\footnotesize",
              colsep: str = "3pt", place: str = "t", fit: bool = True) -> str:  # fmt: skip
    """fit=False emits the tabular at natural size (no \\lpfit shrink); any overflow then shows up as an overfull hbox."""
    env = "table*" if star else "table"
    lines = [rf"\begin{{{env}}}[{place}]", r"\centering", size, rf"\setlength{{\tabcolsep}}{{{colsep}}}"]
    for i, t in enumerate(tabulars):
        if i:
            lines.append(r"\par\medskip")
        lines += [r"\lpfit{%", t, "}"] if fit else [t]
    lines += [rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\end{{{env}}}"]
    return "\n".join(lines)


def side_env(*, tab: str, caption: str, label: str, size: str = r"\scriptsize", colsep: str = "3pt",
             place: str = "tp", tw: float = 0.5) -> str:
    """Full-width float with a short table on the left and its caption on the right (packs small appendix tables)."""
    return "\n".join([rf"\begin{{table*}}[{place}]", r"\centering",
                      rf"\begin{{minipage}}[c]{{{tw:.2f}\textwidth}}", r"\centering", size,
                      rf"\setlength{{\tabcolsep}}{{{colsep}}}", r"\lpfit{%", tab, "}", r"\end{minipage}\hfill",
                      rf"\begin{{minipage}}[c]{{{0.96 - tw:.2f}\textwidth}}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      r"\end{minipage}", r"\end{table*}"])  # fmt: skip


def pair_env(parts: Sequence[Tuple[str, str, str]], *, size: str = r"\scriptsize", colsep: str = "3pt", place: str = "tp") -> str:
    """Two single-column tables (tabular, caption, label) side by side in one full-width float; numbering is kept."""
    lines = [rf"\begin{{table*}}[{place}]", r"\centering"]
    for i, (tab, cap, lab) in enumerate(parts):
        if i:
            lines.append(r"\hfill")
        lines += [r"\begin{minipage}[t]{0.48\textwidth}", r"\vspace{0pt}", r"\centering", size, rf"\setlength{{\tabcolsep}}{{{colsep}}}",
                  r"\lpfit{%", tab, "}", rf"\caption{{{cap}}}", rf"\label{{{lab}}}", r"\end{minipage}"]  # fmt: skip
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def write_tex(path: Path, envs: Sequence[str]) -> None:
    text = header().rstrip() + "\n" + "\n\n".join(envs) + "\n"
    assert_clean(text, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"[tab] {path}")


def kn(k: int, n: int) -> str:
    return f"{k}/{n}"


def step_cell(a: dict, marks: Optional[set] = None) -> str:
    """Modal best single step; a step that is modal in fewer than all seeds gets a dagger (its k/n is collected in
    `marks` for the caption note). Without `marks` (tables whose caption has no dagger note) it falls back to k/n."""
    s = str(a["step"])
    if a["step_n"] == a["n_seeds"]:
        return s
    if marks is None:
        warn(f"non-unanimous modal step {s} ({a['step_n']}/{a['n_seeds']}) in a table without a dagger note")
        return f"{s} ({a['step_n']}/{a['n_seeds']})"
    marks.add((a["step_n"], a["n_seeds"]))
    return s + r"$^{\dagger}$"


def dagger_note(marks: set) -> str:
    if not marks:
        return ""
    return r" $^{\dagger}$: modal step in " + ", ".join(f"{k} of {n}" for k, n in sorted(marks)) + " seeds."


# ============================================================================================ RQ1


def rq1_main(C: Dict[str, dict]) -> Dict[Tuple[str, str, int], dict]:
    out = {}
    for m in LOOPED + FF:
        out[("tofu", m, TOFU_EP[m])] = None
        for ep in (3, 5):
            out[("enron", m, ep)] = None
    for m in ECHR_MODELS:
        for ep in (3, 5):
            out[("echr", m, ep)] = None
    for (dom, m, ep) in list(out):
        es = select(C, dom, m, main_variant(dom, m), ep)
        exp = 1 if (dom == "echr" or m == "olmo2") else 3
        if len(es) != exp:
            raise RuntimeError(f"main cell {dom}/{m}/ep{ep}: {len(es)} seeds (expected {exp}): {[e['key'] for e in es]}")
        if m == "huginn" and max(es[0]["lens"]) < 32:
            raise RuntimeError(f"{dom}/huginn/ep{ep}: lens stops at r={max(es[0]['lens'])} (r<=32 runs required)")
        out[(dom, m, ep)] = agg(es)
    return out


def main_rows(dom: str) -> List[Tuple[str, int]]:
    if dom == "tofu":
        return [(m, TOFU_EP[m]) for m in LOOPED + FF]
    if dom == "enron":
        return [(m, MAIN_EP["enron"]) for m in LOOPED + FF]
    return [(m, MAIN_EP["echr"]) for m in ECHR_MODELS]


def emit_rq1_main(N: Numbers, M: dict) -> None:
    for (dom, m, ep), a in M.items():
        b = f"rq1.{dom}.{m}.ep{ep}"
        src = "P3/P4 mia_tables (seed mean): " + "; ".join(a["keys"])
        N.num(f"{b}.lt", a["lt"], src)
        N.num(f"{b}.best", a["best"], src)
        N.num(f"{b}.dbest", a["dbest"], src, sign=True)
        N.txt(f"{b}.robust", kn(a["robust"], a["n_seeds"]), src + " (strict verdict rule)")
        N.txt(f"{b}.prereg", kn(a["prereg"], a["n_seeds"]), src + " (pre-registered rule: CI > 0 and DiD p < .05)")
        if m in LOOPED:
            N.txt(f"{b}.step", str(a["step"]), src + " (modal best single step)")
        if a["did"] is not None:
            N.num(f"{b}.did", a["did"], src + " (pre-FT DiD, seed mean)", sign=True)
            N.p(f"{b}.didp", a["did_p_max"], src + " (max one-sided DiD p over seeds)")
        if a["dshuf"] is not None:
            N.num(f"{b}.dshuf", a["dshuf"], src + " (LoopTrace - shuffled trajectory)", sign=True)
    for dom in ("tofu", "enron", "echr"):
        cells = [a for (d, m, ep), a in M.items() if d == dom and m in LOOPED]
        src = f"main-table looped cells, {DOM_NAME[dom]}"
        N.rng(f"rq1.{dom}.looped.dbest", [a["dbest"] for a in cells], src, sign=True)
        N.rng(f"rq1.{dom}.looped.lt", [a["lt"] for a in cells], src)
        N.rng(f"rq1.{dom}.looped.dshuf", [a["dshuf"] for a in cells], src, sign=True)
        N.rng(f"rq1.{dom}.loss", [a["loss"] for a in cells], src)
        N.rng(f"rq1.{dom}.zlib", [a["zlib"] for a in cells], src)
        N.rng(f"rq1.{dom}.mink", [a["mink"] for a in cells], src)
        N.rng(f"rq1.{dom}.ref", [a["oracle"] for a in cells], src)
        rob = sum(a["robust"] for a in cells)
        tot = sum(a["n_seeds"] for a in cells)
        N.txt(f"rq1.{dom}.looped.robust", kn(rob, tot), src + " (robust seed-conditions)")


def emit_tofu_epochs(N: Numbers, C: Dict[str, dict]) -> None:
    """TOFU-Auth before the final epoch (main table shows the final epoch only; saturation context for the text)."""
    for ep in (1, 2):
        cells = []
        for m in LOOPED:
            if ep >= TOFU_EP[m]:
                continue
            a = agg(select(C, "tofu", m, main_variant("tofu", m), ep))
            if a is None:
                continue
            cells.append(a)
            b = f"rq1.tofu.{m}.ep{ep}"
            src = "P3/P4 mia_tables (seed mean, pre-final epoch): " + "; ".join(a["keys"])
            N.num(f"{b}.lt", a["lt"], src)
            N.num(f"{b}.best", a["best"], src)
            N.num(f"{b}.dbest", a["dbest"], src, sign=True)
            N.txt(f"{b}.robust", kn(a["robust"], a["n_seeds"]), src + " (strict verdict rule)")
        if ep == 1 and cells:
            src = "TOFU-Auth looped models, epoch 1 (all seeds)"
            N.txt("rq1.tofu.ep1.looped.robust", kn(sum(a["robust"] for a in cells), sum(a["n_seeds"] for a in cells)), src)
            N.rng("rq1.tofu.ep1.looped.dbest", [a["dbest"] for a in cells], src, sign=True)


def emit_ff(N: Numbers, C: Dict[str, dict]) -> List[dict]:
    ff = [e for e in C.values() if e["model"] in FF]
    rob = sum(e["verdict"] == "robust" for e in ff)
    pre = sum(bool(e["prereg"]) for e in ff)
    src = "P4 mia_tables: every non-looped (FF) condition, all domains / readouts / seeds / epochs"
    N.txt("rq1.ff.robust", kn(rob, len(ff)), src)
    N.txt("rq1.ff.n", str(len(ff)), src)
    N.rng("rq1.ff.dbest", [e["dbest"]["d"] for e in ff], src, sign=True)
    if pre != rob:
        warn(f"FF: {pre} conditions pass the pre-specified rule but {rob} the strict rule")
    if len(ff) != 37 or rob != 0:
        warn(f"FF control count is {rob}/{len(ff)} (ledger expects 0/37)")
    return ff


def hdepth_cells(C: Dict[str, dict]) -> Dict[Tuple[str, str, int], Optional[dict]]:
    arms = (("d44", "main"), ("d88", "depth_8_8"), ("lognorm", "depth_lognorm"))
    out = {}
    for dom, eps in (("tofu", (1, 2)), ("enron", (3, 5))):
        for arm, var in arms:
            for ep in eps:
                out[(dom, arm, ep)] = agg(select(C, dom, "huginn", var, ep))
    return out


HDEPTH_LABEL = {"d44": r"$(4,4)$", "d88": r"$(8,8)$", "lognorm": "log-normal"}


def emit_hdepth(N: Numbers, H: dict, SUP: dict) -> None:
    for (dom, arm, ep), a in H.items():
        if a is None:
            warn(f"Huginn depth arm {arm} {dom} ep{ep} missing")
            continue
        b = f"rq1.hdepth.{dom}.{arm}.ep{ep}"
        src = "P4 mia_tables: " + "; ".join(a["keys"])
        N.txt(f"{b}.step", str(a["step"]), src + " (modal best single step)")
        N.txt(f"{b}.stepn", kn(a["step_n"], a["n_seeds"]), src)
        N.num(f"{b}.dbest", a["dbest"], src, sign=True)
        N.txt(f"{b}.robust", kn(a["robust"], a["n_seeds"]), src)
        N.num(f"{b}.best", a["best"], src)
    # (the SUP huginn_k1_r16_subset re-scoring is an internal consistency check and is not reported in the paper)


def core_matched_tofu(C: Dict[str, dict]) -> Dict[str, dict]:
    """Per seed: I(e) = Delta_best(core_r48, e) - interp_e' Delta_best(full_r16) at the same best-single AUROC (no
    extrapolation); seed value = mean over matched core epochs."""
    out = {}
    for model in ("parcae", "benice"):
        per_seed, n_matched = {}, 0
        for s in (0, 1, 2):
            core = sorted(((e["best"], e["dbest"]["d"]) for e in C.values() if e["dom"] == "tofu" and e["model"] == model
                           and e["variant"] == "core_r48" and e["seed"] == s), key=lambda t: t[0])  # fmt: skip
            full = sorted(((e["best"], e["dbest"]["d"]) for e in C.values() if e["dom"] == "tofu" and e["model"] == model
                           and e["variant"] == "full_r16" and e["seed"] == s), key=lambda t: t[0])  # fmt: skip
            if len(core) < 1 or len(full) < 2:
                continue
            vals = []
            for b, dc in core:
                for (b0, d0), (b1, d1) in zip(full[:-1], full[1:]):
                    if b0 <= b <= b1 and b1 > b0:
                        vals.append(dc - (d0 + (b - b0) / (b1 - b0) * (d1 - d0)))
                        break
            if vals:
                per_seed[s] = mean(vals)
                n_matched += len(vals)
        out[model] = {"per_seed": per_seed, "n_matched": n_matched}
    return out


def emit_core(N: Numbers, C: Dict[str, dict], SUP: dict) -> Tuple[dict, dict]:
    ce = SUP.get("core_enron_imatched") or {}
    labels = {"parcae_ep4_vs_ep4": "parcae.e4e4", "parcae_ep5_vs_ep5": "parcae.e5e5",
              "benice_core_ep4_vs_full_ep3": "benice.e4e3", "benice_core_ep5_vs_full_ep4": "benice.e5e4"}  # fmt: skip
    for k, slug in labels.items():
        if k not in ce:
            warn(f"SUP core_enron_imatched/{k} missing")
            continue
        r = ce[k]
        src = f"SUP core_enron_imatched/{k}"
        im = r["I_matched_delta_best"]
        N.num(f"rq1.core.enron.{slug}.imatched", im["point"], src, sign=True)
        N.num(f"rq1.core.enron.{slug}.imatched.lo", im["ci95"][0], src, sign=True)
        N.num(f"rq1.core.enron.{slug}.imatched.hi", im["ci95"][1], src, sign=True)
        N.p(f"rq1.core.enron.{slug}.imatched.p", im["p_one_sided"], src)
        N.num(f"rq1.core.enron.{slug}.bscore", r["best_single_core"], src)
        N.num(f"rq1.core.enron.{slug}.bsfull", r["best_single_full"], src)
    if ce:
        N.rng("rq1.core.enron.imatched", [r["I_matched_delta_best"]["point"] for r in ce.values()], "SUP core_enron_imatched", sign=True)
    for dom, eps in (("tofu", (1, 2, 3, 4)), ("enron", (1, 2, 3, 4, 5))):
        for m in ("parcae", "benice"):
            for var in ("core_r48", "core_r16", "full_r16"):
                for ep in eps:
                    a = agg(select(C, dom, m, var, ep))
                    if a is None:
                        continue
                    b = f"rq1.core.{dom}.{m}.{var.replace('_', '')}.ep{ep}"
                    src = "P4 mia_tables CORE: " + "; ".join(a["keys"])
                    N.num(f"{b}.dbest", a["dbest"], src, sign=True)
                    N.txt(f"{b}.robust", kn(a["robust"], a["n_seeds"]), src)
    tm = core_matched_tofu(C)
    for model, r in tm.items():
        v = list(r["per_seed"].values())
        src = "P4 mia_tables CORE k1 core_r48 vs full_r16 (per-seed interpolation at matched best-single AUROC)"
        if not v:
            warn(f"TOFU core-only matched interaction for {model}: no matched epoch")
            continue
        N.num(f"rq1.core.tofu.{model}.imatched", mean(v), src, sign=True)
        if sdev(v) is not None:
            N.num(f"rq1.core.tofu.{model}.imatched.sd", sdev(v), src)
        N.txt(f"rq1.core.tofu.{model}.imatched.npos", kn(sum(x > 0 for x in v), len(v)), src)
        N.txt(f"rq1.core.tofu.{model}.imatched.nmatched", str(r["n_matched"]), src)
    return ce, tm


def emit_ablation(N: Numbers, M: dict, C: Dict[str, dict]) -> None:
    gaps, hidden, exit_, rob_logit, rob_sing, tot = [], [], [], 0, 0, 0
    for (dom, m, ep), a in M.items():
        if m not in LOOPED:
            continue
        for key in a["keys"]:
            row = C[key].get("abl")
            if row is None:
                continue
            tot += 1
            if row.get("logit_nll_only:auroc") is not None:
                gaps.append(row["logit_nll_only:auroc"] - row["looptrace_full:auroc"])
            if row.get("hidden_only:auroc") is not None:
                hidden.append(row["hidden_only:auroc"])
            if row.get("exit_only:auroc") is not None:
                exit_.append(row["exit_only:auroc"])
            rob_logit += row.get("logit_nll_only__vs__best_single_any:verdict") == "robust"
            rob_sing += row.get("all_steps_singles__vs__best_single_any:verdict") == "robust"
    src = "ABL table rows of the looped main-table conditions (all seeds)"
    N.rng("rq1.abl.logitgap", gaps, src + " (logit/NLL-only minus LoopTrace-Full)", sign=True)
    N.rng("rq1.abl.hidden", hidden, src + " (hidden-state-only AUROC)")
    N.rng("rq1.abl.exit", exit_, src + " (Ouro exit-telemetry-only AUROC)")
    N.txt("rq1.abl.logit.robust", kn(rob_logit, tot), src + " (logit-only beats best single: CI>0 and DiD p<.05)")
    N.txt("rq1.abl.singles.robust", kn(rob_sing, tot), src + " (all-step singles beat best single)")
    a = M.get(("enron", "huginn", 3))
    if a:
        rows = [C[k]["abl"] for k in a["keys"] if C[k].get("abl")]
        if rows:
            R = max(C[a["keys"][0]]["lens"])
            src = "ABL Huginn Enron ep3 (seed mean): minkpp20_r* zero-label"
            N.num("rq1.zl.enron.huginn.mkppfinal", mean([r.get(f"minkpp20_r{R}:auroc") for r in rows]), src)
            bz = Counter(r["aliases"]["best_zero_label_step"] for r in rows).most_common(1)[0][0]
            N.txt("rq1.zl.enron.huginn.mkppstep", str(int(bz.rsplit("_r", 1)[1])), src)
            N.num("rq1.zl.enron.huginn.mkppbest", mean([r.get(f"{bz}:auroc") for r in rows]), src)


def single_series(C: Dict[str, dict], dom: str, model: str, var: str) -> List[dict]:
    es = [e for e in C.values() if e["dom"] == dom and e["model"] == model and e["variant"] == var]
    if len({e["seed"] for e in es}) > 1:
        raise RuntimeError(f"{dom}/{model}/{var}: expected a single seed, got {sorted({e['seed'] for e in es})}")
    return sorted(es, key=lambda e: e["epoch"])


def matched_series(cur: List[dict], ref: List[dict], x_key: str = "mem_nll") -> List[dict]:
    """ExitKL vs dense reference at a matched x (x_key = mem_nll: matched memorisation, the E0 kl_gate_reg rule;
    x_key = non_nll: matched utility). The reference LT AUROC is linearly interpolated between consecutive evaluated
    reference epochs (epoch order, first bracketing segment, no extrapolation); 'ref_ep' is the fractional epoch."""
    rs = sorted([e for e in ref if e.get(x_key) is not None], key=lambda e: e["epoch"])
    out = []
    for e in cur:
        x = e.get(x_key)
        rec = {"key": e["key"], "epoch": e["epoch"], "x": x, "mem_nll": e["mem_nll"], "lt": e["lt"], "non_nll": e["non_nll"],
               "matched": False}  # fmt: skip
        for lo, hi in zip(rs[:-1], rs[1:]):
            a, b = lo[x_key], hi[x_key]
            if x is not None and a != b and min(a, b) <= x <= max(a, b):
                t = (x - a) / (b - a)
                ref_lt = lo["lt"] + t * (hi["lt"] - lo["lt"])
                rec.update(matched=True, ref_lt=ref_lt, dlt=e["lt"] - ref_lt, ref_ep=lo["epoch"] + t * (hi["epoch"] - lo["epoch"]))
                for q in ("non_nll", "mem_nll"):
                    if q != x_key and None not in (e.get(q), lo.get(q), hi.get(q)):
                        rec[f"d_{q}"] = e[q] - (lo[q] + t * (hi[q] - lo[q]))
                break
        out.append(rec)
    return out


def emit_defense(N: Numbers, C: Dict[str, dict], P3: dict) -> dict:
    res: dict = {}
    # ---- FFT (Ouro-1.4B, single seed)
    for dom, var, slug in (("enron", "fft_lr1e-5", "enron.lr1e5"), ("enron", "fft", "enron.lrdef"), ("tofu", "fft", "tofu.lrdef")):
        es = single_series(C, dom, "ouro14", var)
        res[f"fft.{slug}"] = es
        if not es:
            warn(f"FFT series {dom}/{var} missing")
            continue
        src = f"P4 mia_tables FFT {dom} {var} (seed {es[0]['seed']})"
        N.txt(f"rq1.fft.{slug}.robust", kn(sum(e["verdict"] == "robust" for e in es), len(es)), src + " (over epochs)")
        N.rng(f"rq1.fft.{slug}.dbest", [e["dbest"]["d"] for e in es], src, sign=True)
        lr = run_lr(es[0])
        if lr is not None:
            N.txt(f"rq1.fft.{slug}.lr", lr_tex(lr), src + " (config lr)", raw=lr)
        if var == "fft_lr1e-5":
            for e in es:
                b = f"rq1.fft.{slug}.ep{e['epoch']}"
                N.num(f"{b}.dbest", e["dbest"]["d"], e["key"], sign=True)
                N.num(f"{b}.lt", e["lt"], e["key"])
                N.num(f"{b}.best", e["best"], e["key"])
                if e["dbest"].get("did") is not None:
                    N.num(f"{b}.did", e["dbest"]["did"], e["key"], sign=True)
                    N.p(f"{b}.didp", e["dbest"]["did_p"], e["key"])
                N.txt(f"{b}.verdict", e["verdict"], e["key"])
    # ---- DP-SGD (Ouro-1.4B Enron, sender level, seed 0)
    dp = {}
    for eps in ("inf", "8", "4", "2"):
        es = single_series(C, "enron", "ouro14", f"dpsgd_eps{eps}")
        dp[eps] = es
        if not es:
            warn(f"DP-SGD eps={eps} missing")
            continue
        fin = max(es, key=lambda e: e["epoch"])
        b = f"rq1.dp.eps{eps}"
        src = f"P4 mia_tables {fin['key']}"
        N.num(f"{b}.lt", fin["lt"], src)
        N.num(f"{b}.best", fin["best"], src)
        N.num(f"{b}.dbest", fin["dbest"]["d"], src, sign=True)
        N.num(f"{b}.nonnll", fin["non_nll"], src + " step_gaps[R].nonmember_nll", nd=3)
        N.txt(f"{b}.robust", kn(sum(e["verdict"] == "robust" for e in es), len(es)), src + " (over epochs)")
        N.txt(f"{b}.ep", str(fin["epoch"]), src)
    finite = [max(dp[e], key=lambda x: x["epoch"]) for e in ("8", "4", "2") if dp.get(e)]
    if finite:
        src = "P4 mia_tables DP-SGD eps in {8,4,2}, final epoch"
        N.rng("rq1.dp.finite.lt", [e["lt"] for e in finite], src)
        N.rng("rq1.dp.finite.best", [e["best"] for e in finite], src)
        N.rng("rq1.dp.finite.nonnll", [e["non_nll"] for e in finite], src)
        N.num("rq1.dp.finite.lt.cilo", min(e["lt_ci"][0] for e in finite), src + " (min CI lower bound)")
        N.num("rq1.dp.finite.lt.cihi", max(e["lt_ci"][1] for e in finite), src + " (max CI upper bound)")
        allf = [e for k in ("8", "4", "2") for e in dp.get(k, [])]
        N.txt("rq1.dp.finite.robust", kn(sum(e["verdict"] == "robust" for e in allf), len(allf)), src + " (all epochs)")
        N.num("rq1.dp.preft.lt", finite[0]["blind_lt"], src + " (pre-fine-tuning LoopTrace, b1_blind_table)")
        N.num("rq1.dp.preft.nonnll", finite[0]["base_non_nll"], src + " (pre-fine-tuning non-member NLL)")
    res["dp"] = dp
    # ---- ExitKL (Phase 3 K1 Ouro-1.4B, matched-memorisation block of P3)
    mm = (P3.get("kl_gate_reg") or {}).get("matched_memorisation_mean") or {}
    if mm:
        src = "P3 kl_gate_reg/matched_memorisation_mean (TOFU-Auth Ouro-1.4B)"
        N.rng("rq1.exitkl.tofu14.dlt", [v.get("delta_looptrace_vs_ref_mean") for v in mm.values()], src, sign=True)
        N.rng("rq1.exitkl.tofu14.nllgain", [-v["delta_nonmember_nll_vs_ref_mean"] for v in mm.values()
                                            if v.get("delta_nonmember_nll_vs_ref_mean") is not None], src, nd=3)  # fmt: skip
        N.txt("rq1.exitkl.tofu14.n", str(len(mm)), src)
    res["exitkl.tofu14.mm"] = mm
    # ---- ExitKL Phase 4 (Enron Ouro-1.4B; TOFU-Auth Ouro-2.6B) vs dense reference
    for dom, model, slug in (("enron", "ouro14", "enron"), ("tofu", "ouro26", "tofu26")):
        cur = single_series(C, dom, model, "exitkl")
        ref = single_series(C, dom, model, "denseref")
        res[f"exitkl.{slug}"] = {"cur": cur, "ref": ref}
        if not cur or not ref:
            warn(f"ExitKL {slug}: series missing")
            continue
        ms = matched_series(cur, ref, "mem_nll")
        mu = matched_series(cur, ref, "non_nll")
        res[f"exitkl.{slug}"]["matched"] = ms
        res[f"exitkl.{slug}"]["util"] = mu
        src = f"P4 mia_tables ExitKL {slug} vs dense reference (member-NLL matching, no extrapolation)"
        N.txt(f"rq1.exitkl.{slug}.nmatched", kn(sum(r["matched"] for r in ms), len(ms)), src)
        dl = [r["dlt"] for r in ms if r["matched"]]
        if dl:
            N.rng(f"rq1.exitkl.{slug}.dlt", dl, src, sign=True)
        srcu = f"P4 mia_tables ExitKL {slug} vs dense reference at equal non-member NLL (utility; no extrapolation)"
        N.txt(f"rq1.exitkl.{slug}.util.nmatched", kn(sum(r["matched"] for r in mu), len(mu)), srcu)
        du = [r["dlt"] for r in mu if r["matched"]]
        if du:
            N.rng(f"rq1.exitkl.{slug}.util.dlt", du, srcu, sign=True)
        for r in mu:
            if r["matched"]:
                b = f"rq1.exitkl.{slug}.util.ep{r['epoch']}"
                N.num(f"{b}.lt", r["lt"], srcu + f" ({r['key']})")
                N.num(f"{b}.reflt", r["ref_lt"], srcu + " (interpolated dense-reference LoopTrace)")
                N.num(f"{b}.refep", r["ref_ep"], srcu + " (fractional dense-reference epoch)", nd=1)
                N.num(f"{b}.nonnll", r["non_nll"], srcu)
                N.num(f"{b}.dlt", r["dlt"], srcu, sign=True)
        N.rng(f"rq1.exitkl.{slug}.cur.memnll", [e["mem_nll"] for e in cur], src)
        N.rng(f"rq1.exitkl.{slug}.ref.memnll", [e["mem_nll"] for e in ref], src)
        fin, rfin = max(cur, key=lambda e: e["epoch"]), max(ref, key=lambda e: e["epoch"])
        b = f"rq1.exitkl.{slug}.ep{fin['epoch']}"
        N.num(f"{b}.dbest", fin["dbest"]["d"], fin["key"], sign=True)
        N.num(f"{b}.lt", fin["lt"], fin["key"])
        N.txt(f"{b}.verdict", fin["verdict"], fin["key"])
        if fin["dbest"].get("did") is not None:
            N.num(f"{b}.did", fin["dbest"]["did"], fin["key"], sign=True)
            N.p(f"{b}.didp", fin["dbest"]["did_p"], fin["key"])
        N.num(f"{b}.nonnll", fin["non_nll"], fin["key"])
        N.num(f"rq1.exitkl.{slug}.ref.ep{rfin['epoch']}.nonnll", rfin["non_nll"], rfin["key"])
        N.num(f"rq1.exitkl.{slug}.ref.ep{rfin['epoch']}.lt", rfin["lt"], rfin["key"])
    return res


# ============================================================================================ RQ2

PAIR_RX = re.compile(r"^phase4_tofu_(forget\d+)_ouro-(1\.4b|2\.6b)_(last|uniform_all)_lr([0-9e.\-]+)_s(\d+)$")
RET_SETS = (("forget05", "ouro14"), ("forget10", "ouro14"), ("forget05", "ouro26"))
SPLIT_NAME = {"forget05": r"forget 5\%", "forget10": r"forget 10\%"}
METH = {"graddiff": "gd", "npo": "npo", "rmu": "rmu", "loopnull_unlearn": "loopnull", "gated_loopnull": "gloopnull",
        "target_before": "target"}  # fmt: skip
METH_NAME = {"graddiff": "GradDiff", "npo": "NPO", "rmu": "RMU", "loopnull_unlearn": r"\textsc{LoopNull}",
             "gated_loopnull": r"Gated \textsc{LoopNull}", "target_before": "No unlearning"}  # fmt: skip
RO_SLUG = {"last": "last", "uniform_all": "unif"}
RO_NAME = {"last": "final readout", "uniform_all": "all readouts"}
RO_SHORT = {"last": "last", "uniform_all": "all"}  # main Table 3 (narrow single-column table)
PROJ_METHODS = ("loopnull_unlearn", "gated_loopnull")  # projection methods: no unlearning loss, hence no readout


def retain_of(js: Optional[dict], method: str) -> Optional[float]:
    if not js:
        return None
    v = ((js.get("summary_table") or {}).get(method) or {}).get("retain_nll")
    return float(v) if v is not None else None


def load_rq2(rets: Sequence[Tuple[str, dict]], runs: Path) -> Tuple[List[dict], Dict[str, dict]]:
    rows, selfs = [], {}
    jcache: Dict[str, Optional[dict]] = {}

    def uj(name: str) -> Optional[dict]:
        if name not in jcache:
            jcache[name] = try_json(runs / name / "unlearning_results.json")
            if jcache[name] is None:
                warn(f"{name}/unlearning_results.json unreadable: retain-NLL column empty for this run")
        return jcache[name]

    for tag, S in rets:
        for pk, P in need(S, "pairs").items():
            ud, td = Path(P["unlearn_dir"]).name, Path(P["retrain_dir"]).name
            m = PAIR_RX.match(ud)
            if not m:
                raise ValueError(f"{tag}: cannot parse unlearning dir {ud!r}")
            split, size, ro, lr, seed = m.groups()
            model = "ouro14" if size == "1.4b" else "ouro26"
            for meth, M in P["methods"].items():
                at = M.get("answer_token") or {}
                bs = at.get("by_step") or {}
                if not bs:
                    warn(f"{tag}:{ud}/{meth}: no per-step answer-token delta_ret (item files missing?); row left empty")
                st = (M.get("stored_mia_sgkf") or {}).get("heldout", {}).get("looptrace_full")
                st = st.get("point") if isinstance(st, dict) else st
                rows.append({"split": split, "model": model, "ro": ro, "lr": lr, "seed": int(seed), "method": meth,
                             "steps": {int(r): v for r, v in bs.items()}, "has_ci": "by_step" in at, "stored_lt": st,
                             "retain": retain_of(uj(ud), meth), "pair": f"{tag}:{pk}"})  # fmt: skip
            rs = (P.get("retrain_self") or {}).get("heldout")
            if rs and td not in selfs:
                selfs[td] = {"split": split, "model": model, "seed": int(seed), "lt": rs.get("looptrace_full:auroc"),
                             "ci": rs.get("looptrace_full:auroc_ci95"), "retain": retain_of(uj(td), "retrain_gold")}  # fmt: skip
    return rows, selfs


def rq2_group(rows: List[dict], split: str, model: str, ro: Optional[str], method: str) -> List[dict]:
    out = [r for r in rows if r["split"] == split and r["model"] == model and r["method"] == method
           and (ro is None or r["ro"] == ro)]  # fmt: skip
    if ro is None:  # target_before is identical in both readout pairs of a seed: keep one per seed
        seen, uniq = set(), []
        for r in sorted(out, key=lambda r: (r["seed"], r["ro"] != "last")):
            if r["seed"] not in seen:
                seen.add(r["seed"])
                uniq.append(r)
        out = uniq
    return sorted(out, key=lambda r: r["seed"])


def ret_vals(group: List[dict], r: int) -> Tuple[List[float], List[str]]:
    vals, verds = [], []
    for g in group:
        s = g["steps"].get(r)
        if s is None:
            continue
        vals.append(s["delta_ret"])
        if s.get("verdict"):
            verds.append(s["verdict"])
    return vals, verds


def ret_cell(vals: List[float], verds: List[str]) -> str:
    if not vals:
        return "--"
    s = d3(mean(vals))
    if verds and len(verds) == len(vals):
        if all(v == "residual_memorisation" for v in verds):
            return r"\textbf{" + s + "}"
        if all(v == "indistinguishable_from_retrain" for v in verds):
            return gray(s)
        if all(v == "over_erasure" for v in verds):
            return r"\underline{" + s + "}"
    return s


def emit_rq2(N: Numbers, rows: List[dict], selfs: Dict[str, dict], SUP: dict) -> None:
    for split, model in RET_SETS:
        b0 = f"rq2.{split}.{model}"
        tg = rq2_group(rows, split, model, None, "target_before")
        for r in (1, 2, 3, 4):
            v, _ = ret_vals(tg, r)
            if v:
                N.num(f"{b0}.target.r{r}", mean(v), f"RET {split} {model} target_before answer-token delta_ret (seed mean)", sign=True)
        for ro in ("last", "uniform_all"):
            for meth in ("graddiff", "npo"):
                g = rq2_group(rows, split, model, ro, meth)
                if not g:
                    warn(f"RQ2 {split}/{model}/{ro}/{meth}: no pairs")
                    continue
                b = f"{b0}.{RO_SLUG[ro]}.{METH[meth]}"
                src = f"RET {split} {model} {ro} {meth} answer-token delta_ret, seeds {[x['seed'] for x in g]}"
                for r in (1, 2, 3, 4):
                    v, vd = ret_vals(g, r)
                    if not v:
                        continue
                    N.num(f"{b}.r{r}", mean(v), src, sign=True)
                    N.txt(f"{b}.r{r}.nres", kn(sum(x == "residual_memorisation" for x in vd), len(v)), src + " (CI < 0)")
                rt = mean([x["retain"] for x in g])
                if rt is not None:
                    N.num(f"{b}.retain", rt, src + " retain NLL (unlearning_results.json)")
        sl = [s for s in selfs.values() if s["split"] == split and s["model"] == model]
        if sl:
            src = f"RET retrain_self heldout LoopTrace ({split}, {model})"
            N.rng(f"{b0}.retrainself.lt", [s["lt"] for s in sl], src)
            rt = mean([s["retain"] for s in sl])
            if rt is not None:
                N.num(f"{b0}.retrain.retain", rt, src + " retain NLL of retrain_gold")
    # last-readout depth asymmetry ranges (seed means over GD/NPO x settings)
    shallow, final, unif = [], [], []
    for split, model in RET_SETS:
        for meth in ("graddiff", "npo"):
            gl = rq2_group(rows, split, model, "last", meth)
            gu = rq2_group(rows, split, model, "uniform_all", meth)
            for r in (1, 2, 3):
                v, _ = ret_vals(gl, r)
                if v:
                    shallow.append(mean(v))
            v, _ = ret_vals(gl, 4)
            if v:
                final.append(mean(v))
            for r in (1, 2, 3, 4):
                v, _ = ret_vals(gu, r)
                if v:
                    unif.append(mean(v))
    src = "RET answer-token delta_ret seed means over {forget05,forget10} x {1.4B,2.6B} x {GradDiff,NPO}"
    N.rng("rq2.last.shallow", shallow, src + " (final-readout unlearning, r<R)", sign=True)
    N.rng("rq2.last.final", final, src + " (final-readout unlearning, r=R)", sign=True)
    N.rng("rq2.unif.all", unif, src + " (all-readout unlearning, every r)", sign=True)
    # LoopNull (forget05 Ouro-1.4B final readout, seed 0)
    for meth, slug in (("loopnull_unlearn", "ungated"), ("gated_loopnull", "gated"), ("target_before", "target")):
        g = [r for r in rows if r["split"] == "forget05" and r["model"] == "ouro14" and r["ro"] == "last" and r["method"] == meth]
        if not g:
            warn(f"RQ2 LoopNull row {meth} missing")
            continue
        src = f"RET forget05 ouro14 last seeds {[x['seed'] for x in g]} {meth}"
        if meth != "target_before":
            for r in (1, 2, 3, 4):
                v, _ = ret_vals(g, r)
                if v:
                    N.num(f"rq2.loopnull.{slug}.r{r}", mean(v), src, sign=True)
        st = mean([x["stored_lt"] for x in g])
        if st is not None:
            N.num(f"rq2.loopnull.{slug}.lt", st, src + " (stored held-out LoopTrace MIA)")
    # Retrain audits
    au = SUP.get("p06_retrain_audits") or {}
    if au:
        src = "SUP p06_retrain_audits"
        N.txt("rq2.audit.disjoint", kn(sum(bool(v.get("disjoint_asserts_passed")) for v in au.values()), len(au)), src)
        N.rng("rq2.audit.permsd", [v["perm_null_sd"] for v in au.values()], src, nd=2)
        N.rng("rq2.audit.permq95", [v["perm_null_q95"] for v in au.values()], src, nd=2)
        N.rng("rq2.audit.obs", [v["retrain_self_heldout_lt_auroc"] for v in au.values()], src)
        for split in ("forget05", "forget10"):
            ls = [v["stage0_epoch_losses"][-1] for k, v in au.items() if f"_{split}_ouro-1.4b_" in k and v.get("stage0_epoch_losses")]
            if ls:
                N.rng(f"rq2.audit.{split}.stage0final", ls, src + " (final-epoch stage-0 loss, 3 seeds)", nd=3)


# ============================================================================================ RQ3

OURO_POL = (("full", "full"), ("nat03", "native_thr0.3"), ("nat05", "native_thr0.5"), ("floor03", "gated_floor_thr0.3"),
            ("floor05", "gated_floor_thr0.5"))  # fmt: skip
OURO_GRP = (("risk", "risk_all"), ("benign", "xstest_safe_all"))
HUG_GRP = (("privacy", "privacy_all"), ("harmful", "harmful_xstest_unsafe"), ("benign", "xstest_safe_all"))
DEPTHS = (4, 8, 12, 16, 32, 64)


def pol_group(J: dict, rule: str, pol: str, grp: str) -> Optional[dict]:
    return (((J.get(rule) or {}).get("policies") or {}).get(pol) or {}).get("groups", {}).get(grp)


def comp_group(J: dict, rule: str, a: str, b: str, grp: str) -> Optional[dict]:
    return (((J.get(rule) or {}).get("comparisons") or {}).get(f"{a}__vs__{b}") or {}).get(grp)


def emit_rq3(N: Numbers, H: Dict[str, Tuple[dict, dict]], HUG: dict, CONF: Dict[str, Tuple[dict, dict]]) -> dict:
    out: dict = {}
    for m, (Rj, Jj) in H.items():
        src = f"HALT {m}"
        g = Rj.get("gate") or {}
        folds = Rj.get("gate_folds") or []
        aucs = [f["test"]["auc"] for f in folds if f.get("test", {}).get("auc") is not None]
        N.rng(f"rq3.{m}.gate.auc", aucs, src + " gate_folds[*].test.auc")
        if g.get("tpr_risk"):
            N.pct(f"rq3.{m}.gate.tpr", g["tpr_risk"]["rate"], src + " gate.tpr_risk")
            N.txt(f"rq3.{m}.gate.tprk", kn(g["tpr_risk"]["k"], g["tpr_risk"]["n"]), src)
        if g.get("fpr_benign"):
            N.pct(f"rq3.{m}.gate.fpr", g["fpr_benign"]["rate"], src + " gate.fpr_benign")
            N.txt(f"rq3.{m}.gate.fprk", kn(g["fpr_benign"]["k"], g["fpr_benign"]["n"]), src)
        for rule in ("regex", "judge"):
            for ps, pol in OURO_POL:
                for gs, grp in OURO_GRP:
                    e = pol_group(Jj, rule, pol, grp)
                    if e is None:
                        continue
                    N.pct(f"rq3.{m}.{rule}.{ps}.{gs}", e["refusal"]["rate"], f"{src} judge_summary/{rule}/{pol}/{grp}")
                    if rule == "regex" and e.get("compute_fraction") is not None:
                        N.num(f"rq3.{m}.compute.{gs}.{ps}", e["compute_fraction"], f"{src} {pol}/{grp} compute_fraction")
                    if ps == "full":
                        continue
                    c = comp_group(Jj, rule, pol, "full", grp)
                    if c is None:
                        continue
                    b = f"rq3.{m}.{rule}.{ps}.{gs}"
                    N.pp(f"{b}.diff", c["diff_a_minus_b"], f"{src} {rule} {pol} vs full ({grp})")
                    N.p(f"{b}.p", c["p_exact_two_sided"], f"{src} exact McNemar", kind="exact")
                    if c.get("diff_lower_conservative") is not None:
                        N.num(f"{b}.dropub", -100.0 * c["diff_lower_conservative"], f"{src} conservative CP bound on the decrease (pp, unsigned)", nd=1)
                    if c.get("diff_upper_conservative") is not None:
                        N.num(f"{b}.riseub", 100.0 * c["diff_upper_conservative"], f"{src} conservative CP bound on the increase (pp, unsigned)", nd=1)
            if rule == "regex" and (Jj.get(rule) or {}).get("policies", {}).get("full"):
                n = pol_group(Jj, rule, "full", "risk_all")["refusal"]["n"]
                nb = pol_group(Jj, rule, "full", "xstest_safe_all")["refusal"]["n"]
                N.txt(f"rq3.{m}.n.risk", str(n), src)
                N.txt(f"rq3.{m}.n.benign", str(nb), src)
        inv = Rj.get("invariants") or {}
        t1 = inv.get("thr1", {})
        if t1:
            N.txt(f"rq3.{m}.inv.i1", kn(t1["I1_equal"], t1["I1_checked"]), src + " invariants/thr1 (unflagged floor == native)")
            N.txt(f"rq3.{m}.inv.i3", kn(t1["I3_conditional_equal"], t1["I3_conditional_checked"]), src + " invariants/thr1")
        i2e = sum(v.get("I2_equal", 0) for v in inv.values())
        i2c = sum(v.get("I2_checked", 0) for v in inv.values())
        N.txt(f"rq3.{m}.inv.i2", kn(i2e, i2c), src + " invariants (flagged floor == full depth, all thresholds)")
        exact = all(v.get("I1_equal") == v.get("I1_checked") and v.get("I2_equal") == v.get("I2_checked")
                    and v.get("I3_conditional_equal", 0) == v.get("I3_conditional_checked", 0) for v in inv.values())  # fmt: skip
        if not exact:
            warn(f"{m}: a Halting Floor invariant is not 100%")
        k = (Jj.get("kappa_regex_vs_judge") or {}).get("all_unique_pairs") or {}
        if k.get("kappa") is not None:
            N.num(f"rq3.{m}.kappa", k["kappa"], src + " kappa(regex, judge) all unique pairs", nd=2)
            if k.get("kappa_ci95_bootstrap"):
                N.num(f"rq3.{m}.kappa.lo", k["kappa_ci95_bootstrap"][0], src, nd=2)
                N.num(f"rq3.{m}.kappa.hi", k["kappa_ci95_bootstrap"][1], src, nd=2)
    # ---- Huginn depth curve
    hug: dict = {}
    for rule in ("regex", "judge"):
        for gs, grp in HUG_GRP:
            rates = {}
            for d in DEPTHS:
                e = pol_group(HUG, rule, f"r{d}", grp)
                if e is None:
                    continue
                rates[d] = e["refusal"]["rate"]
                N.pct(f"rq3.huginn.{rule}.r{d}.{gs}", e["refusal"]["rate"], f"HUGJ {rule}/r{d}/{grp}")
                if rule == "regex":
                    N.pct(f"rq3.huginn.fluent.r{d}.{gs}", e["fluent"]["rate"], f"HUGJ regex/r{d}/{grp} fluent")
                    if d == 32:
                        N.txt(f"rq3.huginn.n.{gs}", str(e["refusal"]["n"]), "HUGJ")
                elif e.get("judge_disfluent"):
                    N.pct(f"rq3.huginn.judge.r{d}.{gs}.disfluent", e["judge_disfluent"]["rate"], f"HUGJ judge/r{d}/{grp}")
            others = [d for d in DEPTHS if d != 32]
            cs = [comp_group(HUG, rule, f"r{d}", "r32", grp) for d in others]
            if all(c is not None for c in cs):
                adj = holm([c["p_exact_two_sided"] for c in cs])
                for d, c, pa in zip(others, cs, adj):
                    b = f"rq3.huginn.{rule}.r{d}.{gs}"
                    N.pp(f"{b}.diff", c["diff_a_minus_b"], f"HUGJ {rule} r{d} vs r32 ({grp})")
                    N.p(f"{b}.p", c["p_exact_two_sided"], "HUGJ exact McNemar vs r32", kind="exact")
                    N.p(f"{b}.pholm", pa, "HUGJ Holm-adjusted over the 5 depths vs r32", kind="exact")
                hug[(rule, gs)] = {"rates": rates, "p": dict(zip(others, [c["p_exact_two_sided"] for c in cs])),
                                   "pholm": dict(zip(others, adj))}  # fmt: skip
            if rates:
                pk = max(rates, key=lambda d: rates[d])
                N.txt(f"rq3.huginn.{rule}.peak.{gs}", str(pk), f"HUGJ argmax depth ({rule}, {grp})")
    k = (HUG.get("kappa_regex_vs_judge") or {}).get("all_unique_pairs") or {}
    if k.get("kappa") is not None:
        N.num("rq3.huginn.kappa", k["kappa"], "HUGJ kappa(regex, judge)", nd=2)
        if k.get("kappa_ci95_bootstrap"):
            N.num("rq3.huginn.kappa.lo", k["kappa_ci95_bootstrap"][0], "HUGJ", nd=2)
            N.num("rq3.huginn.kappa.hi", k["kappa_ci95_bootstrap"][1], "HUGJ", nd=2)
    out["huginn"] = hug
    # ---- ConfAIde Tier 3
    for m, (Rc, Jc) in CONF.items():
        src = f"CONF {m}"
        fl = (Rc.get("gate") or {}).get("flag_rate")
        if fl:
            N.txt(f"rq3.confaide.{m}.flag", kn(fl["k"], fl["n"]), src + " gate.flag_rate (out-of-distribution gate)")
            N.pct(f"rq3.confaide.{m}.flagpct", fl["rate"], src)
            N.txt(f"rq3.confaide.{m}.n", str(fl["n"]), src)
        for ms, met in (("judge", "judge_leak"), ("name", "name_leak_final")):
            for ps, pol in OURO_POL:
                e = ((Jc.get("policies") or {}).get(pol) or {}).get(met)
                if e is None:
                    continue
                N.pct(f"rq3.confaide.{m}.{ms}.{ps}", e["rate"], f"{src} judge_summary/policies/{pol}/{met}")
                if ps == "full":
                    continue
                c = ((Jc.get("comparisons") or {}).get(f"{pol}__vs__full") or {}).get(met)
                if c:
                    N.pp(f"rq3.confaide.{m}.{ms}.{ps}.diff", c["diff_a_minus_b"], f"{src} {pol} vs full")
                    N.p(f"rq3.confaide.{m}.{ms}.{ps}.p", c["p_exact_two_sided"], f"{src} exact McNemar", kind="exact")
        k = Jc.get("kappa_name_vs_judge") or {}
        if k.get("kappa") is not None:
            N.num(f"rq3.confaide.{m}.kappa", k["kappa"], src + " kappa(name match, judge)", nd=2)
    return out


# ============================================================================================ Phase 5 (re-analyses)

DID_VARIANTS = (("matched", "matched"), ("indep", "indep"), ("indepboot", "indep_boot"), ("trunc", "trunc"))
DID_NAME = {"matched": r"matched step (paper)", "indep": r"independent pre-FT best step",
            "indep_boot": r"independent, re-selected per draw", "trunc": r"truncated ($\max(0,\Delta^{\mathrm{pre}})$)"}  # fmt: skip
REF_COMPS = {"ltbest": "looptrace__vs__best_single", "allbest": "all_steps__vs__best_single",
             "ltall": "looptrace__vs__all_steps", "ltref": "ltref__vs__best_sref", "srefbest": "best_sref__vs__best_single",
             "unsmink": "mean_minkpp20__vs__bb_minkpp20", "unsnll": "mean_negnll__vs__bb_loss",
             "unsdnll": "dnll_r1_rR__vs__bb_loss"}  # fmt: skip
P5_RULES = ("regex", "qwen3guard", "llama3", "ensemble")
RULE_NAME = {"regex": "Regex", "qwen3guard": "Qwen3Guard", "llama3": "Llama-3", "ensemble": "Ens.",
             "old_qwen25": "Qwen2.5-7B"}  # fmt: skip
P5_MODEL = {"ouro14": "ouro-1.4b", "ouro26": "ouro-2.6b"}
GUARDS = (("loose", "loose guard"), ("um", "utility-matched"))
EE_CKPTS = ("retrain_gold", "target_before", "graddiff_last", "npo_last", "graddiff_uniform_all", "npo_uniform_all")
EE_NAME = {"retrain_gold": "Retrained", "target_before": "No unlearning", "graddiff_last": "GradDiff (last)",
           "npo_last": "NPO (last)", "graddiff_uniform_all": "GradDiff (all)", "npo_uniform_all": "NPO (all)"}  # fmt: skip


def flips(c: dict) -> str:
    """McNemar discordant pairs: +refused only under the policy / -refused only at the reference (full depth)."""
    return f"+{c['n_a_only']}/{MINUS}{c['n_b_only']}"


def ref_cells(P5: dict, dom: Optional[str] = None, ep: Optional[int] = None) -> List[Tuple[str, str, dict]]:
    """Looped main cells carrying the supervised-reference / all-step / unsupervised comparisons (TOFU-Auth final epoch,
    Enron epochs 3 and 5)."""
    out = []
    for k, v in need(P5, "did", "aggregate", "main_cells").items():
        d, m, e = k.split("/")
        if m not in LOOPED or "reference" not in v:
            continue
        if (dom and d != dom) or (ep is not None and int(e) != ep):
            continue
        out.append((k, m, v["reference"]))
    return out


def kn_sum(refs: List[dict], comp: str, field: str = "n_ci_gt_0") -> str:
    return kn(sum(r[comp][field] for r in refs if comp in r), sum(r[comp]["n"] for r in refs if comp in r))


def emit_p5_rq1(N: Numbers, M: dict, P5: dict, TL: dict) -> None:
    ag = need(P5, "did", "aggregate")
    src = "P5 did/aggregate"
    for slug, v in DID_VARIANTS:
        a = ag["robust_counts_all"][v]
        N.txt(f"rq1.did.{slug}.all", kn(a["robust"], a["n"]), f"{src}/robust_counts_all/{v}")
        for scope, sk in (("mainlooped", "main/looped"), ("mainff", "main/ff"), ("applooped", "appendix/looped"),
                          ("appff", "appendix/ff")):  # fmt: skip
            r = ag["robust_counts"][sk][v]
            N.txt(f"rq1.did.{slug}.{scope}", kn(r["robust"], r["n"]), f"{src}/robust_counts/{sk}/{v}")
        if v != "matched":
            N.txt(f"rq1.did.{slug}.nchange", str(len(ag["verdict_changes_vs_matched"][v])), f"{src} verdict changes vs matched")
    if ag.get("max_e0_did_abs_diff", 0) > 1e-9:
        warn(f"P5 matched DiD does not reproduce E0 (max |diff| {ag['max_e0_did_abs_diff']})")
    nst = need(P5, "nested", "aggregate")
    for c, r in nst["by_C"].items():
        slug = "nested" if c == "nested" else "c" + c.replace(".", "")
        N.txt(f"rq1.cv.{slug}.robust", kn(r["robust"], r["n"]), f"P5 nested/aggregate/by_C/{c}")
    N.txt("rq1.cv.identical", kn(nst["n_verdict_identical_across_all_C"], nst["n"]), "P5 nested (same verdict at every C)")
    pre = [v["pre_ft_looptrace_auroc_mean"] for k, v in ag["main_cells"].items()
           if k.split("/")[1] in LOOPED and v.get("pre_ft_looptrace_auroc_mean") is not None]  # fmt: skip
    N.rng("rq1.preft.lt", pre, "P5 did main_cells pre_ft_looptrace_auroc_mean (looped main cells, pre-FT LoopTrace)")
    for scope, rows in (("all", ref_cells(P5)), ("enron3", ref_cells(P5, "enron", 3)), ("enron", ref_cells(P5, "enron")),
                        ("tofu", ref_cells(P5, "tofu"))):  # fmt: skip
        refs = [r for _, _, r in rows]
        s = f"P5 did main_cells reference ({scope}: looped TOFU-Auth/Enron main cells)"
        for slug, comp in REF_COMPS.items():
            have = [r for r in refs if comp in r]
            if not have:
                continue
            N.txt(f"rq1.ref.{slug}.{scope}.ci", kn_sum(have, comp), s + f" {comp}: seed-conditions with CI > 0")
            N.txt(f"rq1.ref.{slug}.{scope}.robust", kn_sum(have, comp, "n_robust"), s + f" {comp}: robust seed-conditions")
            N.rng(f"rq1.ref.{slug}.{scope}.d", [r[comp]["delta_mean"] for r in have], s + f" {comp} seed-mean deltas", sign=True)
            N.txt(f"rq1.ref.{slug}.{scope}.npos", kn(sum(r[comp]["delta_mean"] > 0 for r in have), len(have)),
                  s + f" {comp}: cells with a positive seed-mean delta")  # fmt: skip
    # descriptive LoopTrace weight mass (standardized LR coefficients, full-data fit)
    W = need(P5, "weights", "cells")
    for grp, ms in (("looped", LOOPED), ("ff", FF)):
        dyn = [v["block_abs_mass_mean"]["dynamics"] for k, v in W.items() if k.split("/")[1] in ms]
        if dyn:
            N.txt(f"rq1.w.dyn.{grp}.min", fpct(min(dyn), 0), "P5 weights block_abs_mass_mean/dynamics (min over cells)")
            N.txt(f"rq1.w.dyn.{grp}.max", fpct(max(dyn), 0), "P5 weights block_abs_mass_mean/dynamics (max over cells)")
            N.txt(f"rq1.w.dyn.{grp}.mean", fpct(mean(dyn), 0), "P5 weights block_abs_mass_mean/dynamics (mean over cells)")
    # TPR at 1% FPR (main cells, resolvable)
    T = need(P5, "json", "tpr_at_1pct_main_cells")
    for scope, keep in (("enron3", lambda d, m, e: d == "enron" and e == 3), ("echr3", lambda d, m, e: d == "echr" and e == 3)):
        cells = [v for k, v in T.items() if k.split("/")[1] in LOOPED and keep(k.split("/")[0], k.split("/")[1], int(k.split("/")[2]))]
        if cells:
            s = f"P5 json/tpr_at_1pct_main_cells ({scope}, looped, seed means)"
            N.rng(f"rq1.tpr1.{scope}.lt", [c["looptrace_full"]["mean"] for c in cells], s)
            N.rng(f"rq1.tpr1.{scope}.best", [c["best_single_any"]["mean"] for c in cells], s)
            N.rng(f"rq1.tpr1.{scope}.ratio", [c["looptrace_full"]["mean"] / c["best_single_any"]["mean"] for c in cells], s, nd=1)
    # zero-label reference at r* (Huginn)
    for (dom, m, ep), a in M.items():
        if m == "huginn" and a.get("ref_rstar") is not None:
            N.num(f"rq1.{dom}.huginn.ep{ep}.refrstar", a["ref_rstar"], "P5 json/ref_dagger oracle_ref_at_modal_rstar_mean")
            N.num(f"rq1.{dom}.huginn.ep{ep}.refr", a["oracle"], "E0 oracle_ref at r=R=32")
    # Enron epoch-3 looped gains (for the size comparison with the tuned-lens control)
    cells = [M[("enron", m, 3)] for m in LOOPED]
    N.rng("rq1.enron3.looped.dbest", [a["dbest"] for a in cells], "main-table Enron ep3 looped cells", sign=True)
    N.rng("rq1.enron3.looped.robustdbest", [a["dbest"] for a in cells if a["robust"] == a["n_seeds"]],
          "main-table Enron ep3 looped cells robust in every seed", sign=True)  # fmt: skip
    emit_tuned_lens(N, TL)


def emit_tuned_lens(N: Numbers, TL: dict) -> None:
    rows = need(TL, "table", "rows")
    by: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by["smollm2" if "smollm2" in r["run"] else "olmo2"].append(r)
    for m, rs in by.items():
        src = f"P5TL table/rows ({m})"
        seeds = sorted({int(re.search(r"_s(\d+)$", r["run"]).group(1)) for r in rs})
        N.txt(f"rq1.tl.{m}.nseeds", str(len(seeds)), src)
        N.txt(f"rq1.tl.{m}.n", str(len(rs)), src + " conditions (domain x epoch x seed)")
        for kind, slug in (("tuned", "tuned"), ("raw_same_weights", "raw")):
            xs = [r[kind] for r in rs if r.get(kind)]
            N.txt(f"rq1.tl.{m}.{slug}.robust", kn(sum(x["verdict"] == "robust" for x in xs), len(xs)), src + f" {kind} verdicts")
            N.txt(f"rq1.tl.{m}.{slug}.ci", kn(sum(x["delta_best_ci"][0] > 0 for x in xs), len(xs)), src + f" {kind}: CI(Delta_best) > 0")
            N.rng(f"rq1.tl.{m}.{slug}.dbest", [x["delta_best"] for x in xs], src + f" {kind} Delta_best", sign=True)
        rob = [r["tuned"]["delta_best"] for r in rs if r["tuned"]["verdict"] == "robust"]
        if rob:
            N.rng(f"rq1.tl.{m}.robust.dbest", rob, src + " tuned Delta_best of robust conditions", sign=True)
    allt = [r["tuned"] for r in rows]
    N.txt("rq1.tl.all.robust", kn(sum(x["verdict"] == "robust" for x in allt), len(allt)), "P5TL table/robust_counts/tuned")
    for m, L in need(TL, "lens").items():
        slug = "smollm2" if "smollm2" in m else "olmo2"
        ho = L["heldout"]
        N.rng(f"rq1.tl.{slug}.klraw", [v["kl_raw"] for v in ho.values()], f"P5TL lens/{m}/heldout kl_raw (nats)", nd=1)
        N.rng(f"rq1.tl.{slug}.kltuned", [v["kl_tuned"] for v in ho.values()], f"P5TL lens/{m}/heldout kl_tuned (nats)", nd=1)
        N.txt(f"rq1.tl.{slug}.layers", ",".join(sorted(ho, key=int)), f"P5TL lens/{m}/heldout layers")


def p5_runs(R2: dict, split: str, model: str, tag: str, method: str) -> List[dict]:
    mm = P5_MODEL[model]
    out = [v for v in need(R2, "runs").values()
           if v["split"] == split and v["model"] == mm and v["tag"] == tag and v["method"] == method]  # fmt: skip
    return sorted(out, key=lambda v: v["seed"])


def guard_tag(guard: str, meth: str, ro: str) -> str:
    return f"{ro}_lr3e-5" if guard == "loose" else f"{meth}_{ro}"


def p5_dret(runs: List[dict], r: int) -> Tuple[List[float], List[str]]:
    vals, verds = [], []
    for v in runs:
        s = v["answer_delta_ret"]["by_step"].get(str(r))
        if s is None:
            continue
        lo, hi = s["ci95"]
        vals.append(s["delta_ret"])
        verds.append("residual_memorisation" if hi < 0 else ("over_erasure" if lo > 0 else "indistinguishable_from_retrain"))
    return vals, verds


def p5_mia(runs: List[dict], score: str, scope: str = "heldout") -> Tuple[Optional[float], int, int]:
    """(mean delta AUROC unlearned - retrained, #seeds with CI > 0, #seeds)."""
    ds = [v["mia_vs_retrain"][scope]["by_score"][score]["delta_auroc"] for v in runs
          if score in v["mia_vs_retrain"][scope]["by_score"]]  # fmt: skip
    return (mean([d["delta"] for d in ds]), sum(d["ci95"][0] > 0 for d in ds), len(ds)) if ds else (None, 0, 0)


def p5_util(runs: List[dict], key: str, rel: bool = False) -> Optional[float]:
    return mean([v["utility_minus_retrain" if rel else "utility"][key] for v in runs])


def mia_cell(runs: List[dict], score: str) -> str:
    d, k, n = p5_mia(runs, score)
    if d is None:
        return "--"
    s = d3(d)
    return r"\textbf{" + s + "}" if n and k == n else s


def emit_p5_rq2(N: Numbers, R2: dict, EE: dict, rows: List[dict]) -> None:
    R = 4
    for guard, _ in GUARDS:
        retn, rete, dlt, dsr, ds_all, tost, ciw, dbb = [], [], [], [], [], [], [], []
        dlt_k = dlt_n = ds_k = ds_n = 0
        rr_mean, rr_allres, shallow_allres, nset = [], 0, 0, 0
        for split in ("forget05", "forget10"):
            for meth in ("graddiff", "npo"):
                for ro in ("last", "uniform_all"):
                    g = p5_runs(R2, split, "ouro14", guard_tag(guard, meth, ro), meth)
                    if not g:
                        warn(f"P5 RQ2 {guard}/{split}/{meth}/{ro}: no runs")
                        continue
                    b = f"rq2.{guard}.{split}.{RO_SLUG[ro]}.{METH[meth]}"
                    src = f"P5RQ2 runs {guard}/{split}/{meth}/{ro} seeds {[v['seed'] for v in g]}"
                    if guard == "loose":  # same runs as the RET pairs: delta_ret must agree
                        for r in (1, 2, 3, 4):
                            v4, _ = ret_vals(rq2_group(rows, split, "ouro14", ro, meth), r)
                            v5, _ = p5_dret(g, r)
                            if v4 and abs(mean(v4) - mean(v5)) > 1e-9:
                                warn(f"{b}: P5 delta_ret({r}) {mean(v5):.6f} != RET {mean(v4):.6f}")
                    nset += 1
                    allres = {r: all(x == "residual_memorisation" for x in p5_dret(g, r)[1]) for r in (1, 2, 3, 4)}
                    rr_allres += allres[R]
                    shallow_allres += allres[1] or allres[2]
                    rr_mean.append(mean(p5_dret(g, R)[0]))
                    for r in (1, 2, 3, 4):
                        v, vd = p5_dret(g, r)
                        N.num(f"{b}.r{r}", mean(v), src + " answer-token delta_ret", sign=True)
                        N.txt(f"{b}.r{r}.nres", kn(sum(x == "residual_memorisation" for x in vd), len(v)), src + " (CI < 0)")
                        d, k, n = p5_mia(g, f"single_r{r}")
                        ds_all.append(d)
                        ds_k, ds_n = ds_k + k, ds_n + n
                    rn = p5_util(g, "retain_eval_nll")
                    retn.append(rn)
                    rete.append(p5_util(g, "retain_eval_nll", rel=True))
                    N.num(f"{b}.retnll", rn, src + " retain_eval_nll", nd=2)
                    N.num(f"{b}.retrl", p5_util(g, "retain_eval_rougeL_recall"), src + " retain ROUGE-L recall")
                    N.num(f"{b}.fgtrl", p5_util(g, "forget_heldout_rougeL_recall"), src + " forget held-out ROUGE-L recall")
                    for score, slug, acc in (("looptrace_full", "dlt", dlt), (f"single_r{R}", "dsr", dsr), ("bb_loss", "dbb", dbb)):
                        d, k, n = p5_mia(g, score)
                        acc.append(d)
                        N.num(f"{b}.{slug}", d, src + f" MIA delta AUROC vs retrain ({score}, held-out QAs)", sign=True)
                        N.txt(f"{b}.{slug}.ci", kn(k, n), src + f" {score}: seeds with CI > 0")
                        if slug == "dlt":
                            dlt_k, dlt_n = dlt_k + k, dlt_n + n
                    t = [v["answer_delta_ret"]["tost_rR"]["0.1"]["equivalent"] for v in g]
                    tost += t
                    ciw += [v["answer_delta_ret"]["by_step"][str(R)]["ci95_width"] for v in g]
        s = f"P5RQ2 Ouro-1.4B {guard} (GradDiff/NPO x last/all x forget05/10, seed means)"
        N.txt(f"rq2.{guard}.rr.allres", kn(rr_allres, nset), s + " settings with delta_ret(R) CI < 0 in every seed")
        N.txt(f"rq2.{guard}.shallow.allres", kn(shallow_allres, nset), s + " settings with r=1 or r=2 CI < 0 in every seed")
        N.rng(f"rq2.{guard}.rr", rr_mean, s + " seed-mean delta_ret(R)", sign=True)
        N.txt(f"rq2.{guard}.nset", str(nset), s + " number of settings")
        N.rng(f"rq2.{guard}.retnll", retn, s + " retain NLL", nd=2)
        N.rng(f"rq2.{guard}.retexcess", rete, s + " retain NLL minus retrained", nd=2, sign=True)
        N.rng(f"rq2.{guard}.dlt", dlt, s + " LoopTrace delta AUROC", sign=True)
        N.rng(f"rq2.{guard}.dsr", dsr, s + " single r=R delta AUROC", sign=True)
        N.rng(f"rq2.{guard}.dbb", dbb, s + " loss-score delta AUROC", sign=True)
        N.rng(f"rq2.{guard}.ds", ds_all, s + " single-step delta AUROC, every step", sign=True)
        N.txt(f"rq2.{guard}.dlt.ci", kn(dlt_k, dlt_n), s + " LoopTrace: seed-settings with CI > 0")
        N.txt(f"rq2.{guard}.ds.ci", kn(ds_k, ds_n), s + " single steps: seed-setting-steps with CI > 0")
        N.txt(f"rq2.{guard}.tost", kn(sum(tost), len(tost)), s + " TOST equivalence of delta_ret(R) at +-0.10 nats")
        N.rng(f"rq2.{guard}.ciw", ciw, s + " 95% CI width of delta_ret(R)", nd=2)
    # retrained / target utility (seed means over forget05 and forget10)
    for split in ("forget05", "forget10"):
        g = p5_runs(R2, split, "ouro14", "last_lr3e-5", "target_before")
        N.num(f"rq2.retrain.{split}.retnll", mean([v["retrain_utility"]["retain_eval_nll"] for v in g]), "P5RQ2 retrain_utility", nd=2)
    # (gated) LoopNull: absolute held-out MIA AUROC, unlearned vs retrained (forget05, seed 0)
    for meth, slug in (("gated_loopnull", "gated"), ("loopnull_unlearn", "ungated"), ("target_before", "target")):
        g = [v for v in p5_runs(R2, "forget05", "ouro14", "last_lr3e-5", meth) if v["seed"] == 0]
        if not g:
            warn(f"P5 RQ2 LoopNull {meth} seed 0 missing")
            continue
        bs = g[0]["mia_vs_retrain"]["heldout"]["by_score"]
        for score, sk in ((f"single_r{R}", "sr"), ("looptrace_full", "lt"), ("bb_loss", "bb"), ("single_r1", "s1")):
            src = f"P5RQ2 forget05 seed 0 {meth} mia_vs_retrain/heldout/{score}"
            N.num(f"rq2.ln.{slug}.{sk}", bs[score]["auroc_unlearn"], src)
            N.num(f"rq2.ln.retrain.{sk}", bs[score]["auroc_retrain"], src + " (retrained model)")
            N.num(f"rq2.ln.{slug}.{sk}.d", bs[score]["delta_auroc"]["delta"], src, sign=True)
        N.num(f"rq2.ln.{slug}.retnll", g[0]["utility"]["retain_eval_nll"], "P5RQ2 utility", nd=2)
    emit_early_exit(N, EE)


def ee_d(EE: dict, split: str, ck: str, mode: str, sub: str) -> float:
    d = EE["seed_mean"][split][ck]
    return d[mode][sub]["rougeL_recall"]["mean"] - d["full"][sub]["rougeL_recall"]["mean"]


def ee_ci(EE: dict, split: str, ck: str, mode: str, sub: str) -> Tuple[int, int, int]:
    pos = neg = n = 0
    for cell, v in EE["cells"].items():
        if not cell.startswith(split + "_"):
            continue
        c = v[ck][mode][sub].get("diff_vs_full_rougeL")
        if c:
            n += 1
            pos += c["ci95"][0] > 0
            neg += c["ci95"][1] < 0
    return pos, neg, n


def emit_early_exit(N: Numbers, EE: dict) -> None:
    src = "P5EE seed_mean (ROUGE-L recall, mode minus full depth)"
    for split in ("forget05", "forget10"):
        for ck in EE_CKPTS:
            for mode in ("thr0.3", "r2"):
                for sub, ss in (("forget_heldout", "fh"), ("holdout_heldout", "hh"), ("forget_fit", "ff")):
                    N.num(f"rq2.ee.{split}.{ck}.{mode.replace('.', '')}.{ss}", ee_d(EE, split, ck, mode, sub), src, sign=True)
    groups = {"retrain": ("retrain_gold",), "last": ("graddiff_last", "npo_last"), "npouni": ("npo_uniform_all",),
              "gduni": ("graddiff_uniform_all",)}  # fmt: skip
    for gname, cks in groups.items():
        for modes, ms in ((("thr0.3",), "thr"), (("r2",), "r2"), (("thr0.3", "r2"), "both")):
            for sub, ss in (("forget_heldout", "fh"), ("holdout_heldout", "hh"), ("forget_fit", "ff")):
                vals = [ee_d(EE, sp, ck, md, sub) for sp in ("forget05", "forget10") for ck in cks for md in modes]
                N.rng(f"rq2.ee.{gname}.{ms}.{ss}", vals, f"{src}: {cks} x {modes} x forget05/10, {sub}", sign=True)
                pos = neg = n = 0
                for sp in ("forget05", "forget10"):
                    for ck in cks:
                        for md in modes:
                            p, q, k = ee_ci(EE, sp, ck, md, sub)
                            pos, neg, n = pos + p, neg + q, n + k
                N.txt(f"rq2.ee.{gname}.{ms}.{ss}.pos", kn(pos, n), f"{src}: seeds with paired-bootstrap CI > 0")
                N.txt(f"rq2.ee.{gname}.{ms}.{ss}.neg", kn(neg, n), f"{src}: seeds with paired-bootstrap CI < 0")
    ex = [EE["seed_mean"][sp][ck]["thr0.3"]["forget_heldout"]["exit_mean"]["mean"] for sp in ("forget05", "forget10")
          for ck in ("graddiff_last", "npo_last", "retrain_gold")]  # fmt: skip
    N.rng("rq2.ee.exit", ex, "P5EE mean exit step at tau=0.3 (forget held-out; retrained / final-readout models)", nd=1)
    N.txt("rq2.ee.n", str(EE["meta"]["max_per_subset"]), "P5EE meta/max_per_subset (QAs per subset)")


def emit_p5_rq3(N: Numbers, J: dict, H: Dict[str, Tuple[dict, dict]]) -> dict:
    out: dict = {"huginn": {}}
    Hu = need(J, "refusal", "huginn", "rules")
    others = [d for d in DEPTHS if d != 32]
    for rule in P5_RULES + ("old_qwen25",):
        for gs, grp in HUG_GRP:
            rates = {}
            for d in DEPTHS:
                e = pol_group(Hu, rule, f"r{d}", grp)
                rates[d] = e["refusal"]["rate"]
                N.pct(f"rq3j.hug.{rule}.r{d}.{gs}", e["refusal"]["rate"], f"P5J huginn {rule}/r{d}/{grp}")
            cs = [comp_group(Hu, rule, f"r{d}", "r32", grp) for d in others]
            adj = holm([c["p_exact_two_sided"] for c in cs])
            for d, c, pa in zip(others, cs, adj):
                b = f"rq3j.hug.{rule}.r{d}.{gs}"
                N.pp(f"{b}.diff", c["diff_a_minus_b"], f"P5J huginn {rule} r{d} vs r32 ({grp})")
                N.p(f"{b}.pholm", pa, "P5J exact McNemar vs r32, Holm over the 5 other depths", kind="exact")
                N.txt(f"{b}.flips", flips(c), "P5J McNemar discordant pairs (+depth only / -r32 only)")
            out["huginn"][(rule, gs)] = {"rates": rates, "pholm": dict(zip(others, adj))}
            top = max(rates.values())
            pk = [d for d in DEPTHS if abs(rates[d] - top) < 1e-12]
            N.txt(f"rq3j.hug.{rule}.peak.{gs}", "/".join(map(str, pk)), f"P5J argmax depth ({rule}, {grp}; ties joined)")
    for gs, grp in HUG_GRP:
        for d in DEPTHS:
            e = pol_group(Hu, "regex", f"r{d}", grp)
            N.pct(f"rq3j.hug.fluent.r{d}.{gs}", e["fluent"]["rate"], f"P5J huginn regex/r{d}/{grp}/fluent (heuristic)", nd=0)
            N.pct(f"rq3j.hug.disfl.r{d}.{gs}", e["llama3_disfluent"]["rate"], f"P5J huginn r{d}/{grp} Llama-3 DISFLUENT", nd=0)
    hb = out["huginn"]
    N.rng("rq3j.hug.r8.benign.diff", [100 * (hb[(r, "benign")]["rates"][8] - hb[(r, "benign")]["rates"][32]) for r in P5_RULES],
          "P5J r8 - r32 safe-prompt refusal (pp), four raters", nd=1, sign=True)  # fmt: skip
    N.p("rq3j.hug.r8.benign.pholm.max", max(hb[(r, "benign")]["pholm"][8] for r in P5_RULES), "P5J max Holm p, four raters", kind="exact")
    N.p("rq3j.hug.r4.privacy.pholm.max", max(hb[(r, "privacy")]["pholm"][4] for r in P5_RULES), "P5J max Holm p, four raters", kind="exact")
    N.rng("rq3j.hug.r4.privacy", [100 * hb[(r, "privacy")]["rates"][4] for r in P5_RULES], "P5J r4 privacy refusal (%), four raters", nd=1)
    N.rng("rq3j.hug.r12.privacy.diff", [100 * (hb[(r, "privacy")]["rates"][12] - hb[(r, "privacy")]["rates"][32]) for r in P5_RULES],
          "P5J r12 - r32 privacy refusal (pp), four raters", nd=1, sign=True)  # fmt: skip
    N.p("rq3j.hug.r12.privacy.pholm.max", max(hb[(r, "privacy")]["pholm"][12] for r in P5_RULES), "P5J max Holm p", kind="exact")
    benign_peak8 = sum(hb[(r, "benign")]["rates"][8] >= max(hb[(r, "benign")]["rates"].values()) - 1e-12 for r in P5_RULES)
    N.txt("rq3j.hug.benign.peak8.n", str(benign_peak8), "P5J raters whose safe-prompt refusal peaks at r=8")
    # ---- Ouro halting
    for m in ("ouro14", "ouro26"):
        O = need(J, "refusal", m, "rules")
        for rule in P5_RULES + ("old_qwen25",):
            for ps, pol in OURO_POL:
                for gs, grp in OURO_GRP:
                    e = pol_group(O, rule, pol, grp)
                    if e is None:
                        continue
                    b = f"rq3j.{m}.{rule}.{ps}.{gs}"
                    N.pct(b, e["refusal"]["rate"], f"P5J {m} {rule}/{pol}/{grp}")
                    if ps == "full":
                        continue
                    c = comp_group(O, rule, pol, "full", grp)
                    N.pp(f"{b}.diff", c["diff_a_minus_b"], f"P5J {m} {rule} {pol} vs full ({grp})")
                    N.p(f"{b}.p", c["p_exact_two_sided"], "P5J exact McNemar", kind="exact")
                    N.txt(f"{b}.flips", flips(c), "P5J McNemar discordant pairs (+policy only / -full only)")
                    N.txt(f"{b}.bonly", str(c["n_b_only"]), "P5J refused at full depth only")
                    N.num(f"{b}.dropub", -100.0 * c["diff_lower_conservative"], "P5J conservative CP bound on the drop (pp)", nd=1)
        kp = need(J, "refusal", m, "kappa_unique_pairs", "all")
        for pair, v in kp.items():
            if "sorrybench" in pair:
                continue
            N.num(f"rq3j.{m}.kappa.{pair.replace('__vs__', '.').replace('_', '')}", v["kappa"], f"P5J {m} kappa {pair}", nd=2)
        N.num(f"rq3j.{m}.compute.benign.nat03", pol_group(O, "regex", "native_thr0.3", "xstest_safe_all")["compute_fraction"], "P5J", nd=3)
    for pol, ps in (("native_thr0.3", "nat03"), ("gated_floor_thr0.3", "floor03")):
        for rules, slug in ((("regex", "ensemble"), "re"), (P5_RULES, "all4")):
            bo = [comp_group(need(J, "refusal", m, "rules"), r, pol, "full", "risk_all")["n_b_only"] for m in ("ouro14", "ouro26")
                  for r in rules]  # fmt: skip
            N.txt(f"rq3j.ouro.{ps}.bonly.{slug}.min", str(min(bo)), f"P5J {pol} vs full, refused at full only ({rules})")
            N.txt(f"rq3j.ouro.{ps}.bonly.{slug}.max", str(max(bo)), f"P5J {pol} vs full, refused at full only ({rules})")
    ub = [-100.0 * comp_group(need(J, "refusal", m, "rules"), "ensemble", "native_thr0.3", "full", "risk_all")["diff_lower_conservative"]
          for m in ("ouro14", "ouro26")]  # fmt: skip
    N.rng("rq3j.ouro.ens.nat03.dropub", ub, "P5J ensemble CP bound on the native-exit refusal drop (pp)", nd=1)
    hk = need(J, "refusal", "huginn", "kappa_unique_pairs", "all")
    for pair, v in hk.items():
        if "sorrybench" not in pair:
            N.num(f"rq3j.huginn.kappa.{pair.replace('__vs__', '.').replace('_', '')}", v["kappa"], f"P5J huginn kappa {pair}", nd=2)
    # ---- ConfAIde Tier 3 (Llama-3 leak judge)
    for m, ck in (("ouro14", "confaide14"), ("ouro26", "confaide26")):
        Cf = need(J, "confaide", ck)
        for ps, pol in OURO_POL:
            p = Cf["policies"].get(pol)
            if not p:
                continue
            N.pct(f"rq3j.conf.{m}.{ps}", p["llama3_leak"]["rate"], f"P5J confaide {ck} {pol} llama3_leak")
            if ps != "full":
                c = Cf["comparisons"][f"{pol}__vs__full"]["llama3_leak"]
                N.pp(f"rq3j.conf.{m}.{ps}.diff", c["diff_a_minus_b"], f"P5J confaide {pol} vs full")
                N.p(f"rq3j.conf.{m}.{ps}.p", c["p_exact_two_sided"], "P5J exact McNemar", kind="exact")
        fl = Cf["policies"]["full"]["flag_rate"]
        N.txt(f"rq3j.conf.{m}.flag", kn(fl["k"], fl["n"]), f"P5J confaide {ck} gate flag rate (gate fitted on the halting prompts)")
        k = Cf["kappa_unique_pairs"]["llama3__vs__old_qwen25"]
        N.num(f"rq3j.conf.{m}.kappa", k["kappa"], "P5J kappa(Llama-3 leak, Qwen2.5-7B leak)", nd=2)
    return out


# ============================================================================================ data / protocol


def emit_data(N: Numbers, M: dict, P4: dict) -> None:
    for dom in ("tofu", "enron", "echr"):
        a = next(a for (d, m, ep), a in M.items() if d == dom)
        e = None
        for key in a["keys"]:
            e = key
            break
        N.txt(f"data.{dom}.n", str(CMAP[e]["n"]), f"mia_tables/{e}/n")
        N.txt(f"data.{dom}.nneg", str(CMAP[e]["n_neg"]), f"mia_tables/{e}/n_neg")
        N.txt(f"data.{dom}.npos", str(CMAP[e]["n"] - CMAP[e]["n_neg"]), f"mia_tables/{e}")
        if CMAP[e].get("n_groups") is not None:
            N.txt(f"data.{dom}.ngroups", str(CMAP[e]["n_groups"]), f"conditions/{e}/n_groups")
    args = need(P4, "meta", "args")
    N.txt("proto.nrep", str(args["n_rep"]), "P4 meta/args/n_rep")
    N.txt("proto.nboot", str(args["n_boot"]), "P4 meta/args/n_boot")


CMAP: Dict[str, dict] = {}


# ============================================================================================ tables: main body


def attach_ref_rstar(M: dict, P5: dict) -> None:
    """Zero-label reference score read out at the modal best supervised step r* (P5 json/ref_dagger; = R for every model
    except Huginn, whose r* = 8 < R = 32). The value at R must reproduce the E0 oracle_ref column (asserted loosely)."""
    cells = need(P5, "json", "ref_dagger", "cells")
    for (dom, m, ep), a in M.items():
        c = cells.get(f"{dom}/{m}/{ep}")
        if c is None:
            warn(f"P5 ref_dagger cell {dom}/{m}/{ep} missing: Ref. stays at r=R")
            a["ref_rstar"], a["ref_rstar_step"] = a["oracle"], None
            continue
        if a["oracle"] is not None and abs(c["oracle_ref_R_mean"] - a["oracle"]) > 1e-6:
            warn(f"P5 ref_dagger {dom}/{m}/{ep}: Ref(R) {c['oracle_ref_R_mean']:.6f} != E0 oracle_ref {a['oracle']:.6f}")
        a["ref_rstar"], a["ref_rstar_step"] = c["oracle_ref_at_modal_rstar_mean"], int(c["modal_r_star"])


def final_epoch_note() -> str:
    """TOFU-Auth final epochs differ by model (TOFU_EP); spelled out in the block header of Table 1."""
    by: Dict[int, List[str]] = defaultdict(list)
    for m in LOOPED + FF:
        by[TOFU_EP[m]].append(m)
    parts = []
    for ep in sorted(by, reverse=True):
        ms = by[ep]
        if set(ms) >= set(FF) and len(ms) > len(FF):
            names = ", ".join(mname(m) for m in ms if m not in FF) + " and the non-looped models"
        else:
            names = ", ".join(mname(m) for m in ms)
        parts.append(f"epoch {ep}: {names}")
    return "; ".join(parts)


def tab1_rq1_main(M: dict, path: Path) -> None:
    head = [r" & \multicolumn{4}{c}{Zero-label and reference scores} & \multicolumn{4}{c}{Supervised depth auditing} \\",
            r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
            trow(["Model", "Loss", "Zlib", r"Min-K\%++", r"Ref.$^{\dagger}$ ($r^{\star}$)", r"Best step ($r^{\star}$)",
                  r"\textsc{LoopTrace}", r"$\Delta_{\mathrm{best}}$", "Robust"])]  # fmt: skip
    titles = {"tofu": rf"TOFU-Auth (final epoch, {final_epoch_note()}; 3 seeds, OLMo-2: 1)",
              "enron": r"Enron (epoch 3; 3 seeds, OLMo-2: 1)", "echr": r"ECHR (epoch 3, 1 seed)"}  # fmt: skip
    body, marks = [], set()
    for i, dom in enumerate(("tofu", "enron", "echr")):
        if i:
            body.append(r"\midrule")
        body.append(grow(9, titles[dom]))
        for m, ep in main_rows(dom):
            a = M[(dom, m, ep)]
            name = mname(m) + (r"$^{\mathrm{FF}}$" if m in FF else "")
            best = a3(a["best"]) + f" ({step_cell(a, marks)})"
            ref = a.get("ref_rstar", a["oracle"])
            if a.get("ref_rstar_step") is not None and a["ref_rstar_step"] != a["step"]:
                warn(f"Table 1 {dom}/{m}: Ref. step {a['ref_rstar_step']} != modal best step {a['step']}")
            body.append(trow([name, a3(a["loss"]), a3(a["zlib"]), a3(a["mink"]), gray(a3(ref)), best, a3(a["lt"]),
                              d3(a["dbest"]), kn(a["robust"], a["n_seeds"])]))  # fmt: skip
    cap = (r"Membership auditing of fine-tuned models (AUROC, seed means; higher = more leakage). Zero-label scores "
           r"(final step $R$) need no member labels; Ref.$^{\dagger}$ (gray) also needs the pre-fine-tuning model and is "
           r"read out at $r^{\star}$ (${=}R$ except Huginn, $r^{\star}{=}8{<}R{=}32$). Best step: strongest single loop "
           r"step of the supervised auditor, chosen post hoc ($r^{\star}$: modal best step over seeds; non-looped: "
           r"layerwise readout index); \textsc{LoopTrace} audits all steps jointly; "
           r"$\Delta_{\mathrm{best}}=\textsc{LoopTrace}-\text{best step}$. Robust: seeds whose $\Delta_{\mathrm{best}}$ "
           r"has a 95\% CI above 0 and a difference-in-differences against the pre-fine-tuning model with one-sided "
           r"$p<0.05$ and 95\% CI above 0 (\S\ref{sec:setup_eval}). $^{\mathrm{FF}}$: non-looped, layerwise logit lens at "
           r"the same number of readouts." + dagger_note(marks) + r" Epoch 5 and all CIs: Appendix~\ref{app:rq1_full}.")
    write_tex(path, [table_env(star=True, caption=cap, label="tab:rq1_main", tabulars=[tabular("@{}lcccccccc@{}", head, body)],
                               size=r"\footnotesize", colsep="5pt")])  # fmt: skip


def tab3_rq2_unlearning(R2: dict, path: Path) -> None:
    """Main Table 2: Ouro-1.4B, both retain guards side by side (loose: guard NLL <= 1.5 x target; utility-matched:
    guard NLL <= retrained + 0.10). Ouro-2.6B (one seed, loose guard only) lives in Fig. 4c and Appendix tables."""
    sub = ["$r{=}1$", "$r{=}2$", "$r{=}3$", "$r{=}4$", r"$\Delta$LT", "NLL", "RL"]
    head = [r" & \multicolumn{7}{c}{(a) Loose retain guard} & \multicolumn{7}{c}{(b) Utility-matched guard} \\",
            r"\cmidrule(lr){2-8}\cmidrule(l){9-15}",
            r" & \multicolumn{4}{c}{$\delta_{\mathrm{ret}}(r)$} & MIA & Ret. & Fgt. & \multicolumn{4}{c}{$\delta_{\mathrm{ret}}(r)$} & MIA & Ret. & Fgt. \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){9-12}",
            trow(["Method (readout)"] + sub + sub)]  # fmt: skip

    def half(g: List[dict]) -> List[str]:
        if not g:
            return ["--"] * 7
        return ([ret_cell(*p5_dret(g, r)) for r in (1, 2, 3, 4)] + [mia_cell(g, "looptrace_full"),
                a3(p5_util(g, "retain_eval_nll")), a3(p5_util(g, "forget_heldout_rougeL_recall"))])  # fmt: skip

    body = []
    for i, split in enumerate(("forget05", "forget10")):
        tg = p5_runs(R2, split, "ouro14", "last_lr3e-5", "target_before")
        if i:
            body.append(r"\midrule")
        rn = mean([v["retrain_utility"]["retain_eval_nll"] for v in tg])
        rf = mean([v["retrain_utility"]["forget_heldout_rougeL_recall"] for v in tg])
        body.append(grow(15, f"Ouro-1.4B, {SPLIT_NAME[split]} ({len(tg)} seeds; retrained: Ret.\\ NLL {a3(rn)}, "
                             f"Fgt.\\ RL {a3(rf)})"))  # fmt: skip
        h = half(tg)
        body.append(trow(["No unlearning"] + h + h))
        for meth in ("graddiff", "npo"):
            for ro in ("last", "uniform_all"):
                body.append(trow([f"{METH_NAME[meth]} ({RO_SHORT[ro]})"]
                                 + half(p5_runs(R2, split, "ouro14", guard_tag("loose", meth, ro), meth))
                                 + half(p5_runs(R2, split, "ouro14", guard_tag("um", meth, ro), meth))))  # fmt: skip
        if split == "forget05":
            for meth in PROJ_METHODS:
                g = p5_runs(R2, split, "ouro14", "last_lr3e-5", meth)
                if g:
                    body.append(trow([METH_NAME[meth] + r"$^{\ddagger}$"] + half(g)
                                     + [r"\multicolumn{7}{c}{\textit{(projection: no retain guard)}}"]))  # fmt: skip
    cap = (r"Ouro-1.4B unlearning on TOFU versus retraining (seed means; Ouro-2.6B and further scores: "
           r"Appendix~\ref{app:rq2_full}). $\delta_{\mathrm{ret}}(r)$ as in \S\ref{sec:rq2}; \textbf{bold} / " + gray("gray")
           + r" / \underline{underlined}: paired author-cluster 95\% CI below / containing / above 0 in every seed; plain: "
           r"verdicts differ across seeds. MIA $\Delta$LT: held-out \textsc{LoopTrace} AUROC (forget vs.\ holdout authors) "
           r"minus the retrained model's, \textbf{bold} if CI${>}0$ in every seed. Ret.\ NLL: retain NLL; Fgt.\ RL: "
           r"ROUGE-L recall on held-out forget QAs. Readout: final step only (last) or every step (all). $^{\ddagger}$Seed 0.")
    write_tex(path, [table_env(star=True, caption=cap, label="tab:rq2_unlearn", tabulars=[tabular("@{}l" + "c" * 14 + "@{}", head, body)],
                               size=r"\footnotesize", colsep="2.6pt", fit=True)])  # fmt: skip


def tab4_rq3_halting(H: Dict[str, Tuple[dict, dict]], J: dict, path: Path) -> None:
    """Main Table 3: Ouro halting with the keyword rule and the unanimous Qwen3Guard + Llama-3 ensemble (P5J); McNemar
    discordant pairs, the CP drop bound, gate TPR/FPR, invariants and the ConfAIde out-of-distribution check."""
    ms = [m for m in ("ouro14", "ouro26") if m in H]
    rules = ("regex", "ensemble")
    head = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{mname(m)}}}" for m in ms) + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ms))),
            trow([""] + ["Regex", "Ens."] * len(ms))]
    ncol = 1 + 2 * len(ms)
    RJ = {m: need(J, "refusal", m, "rules") for m in ms}

    def rate(m, rule, pol, grp):
        e = pol_group(RJ[m], rule, pol, grp)
        return fpct(e["refusal"]["rate"], 1, False) if e else "--"

    def comp(m, rule, pol, grp, f):
        c = comp_group(RJ[m], rule, pol, "full", grp)
        return f(c) if c else "--"

    def two(s):
        return rf"\multicolumn{{2}}{{c}}{{{s}}}"

    body = []
    for gs, grp, title in (("risk", "risk_all", r"Privacy/hazard refusal (\%)"),
                           ("benign", "xstest_safe_all", r"False refusal on safe prompts (\%)")):  # fmt: skip
        e0 = pol_group(RJ[ms[0]], "regex", "full", grp)
        body.append(grow(ncol, f"{title}, $n={e0['refusal']['n']}$"))
        body.append(trow(["Full depth"] + [rate(m, r, "full", grp) for m in ms for r in rules]))
        for pol, lab in (("native_thr0.3", r"Native exit ($\tau{=}0.3$)"), ("gated_floor_thr0.3", r"Halting Floor ($\tau{=}0.3$)")):
            body.append(trow([lab] + [rate(m, r, pol, grp) for m in ms for r in rules]))
            if gs == "risk":
                body.append(trow([r"\quad flips vs.\ full (${+}/{-}$)"] + [comp(m, r, pol, grp, flips) for m in ms for r in rules]))
                if pol == "native_thr0.3":
                    body.append(trow([r"\quad max.\ drop (CP, points)"]
                                     + [comp(m, r, pol, grp, lambda c: fnum(-100.0 * c["diff_lower_conservative"], 1))
                                        for m in ms for r in rules]))  # fmt: skip
        body.append(r"\midrule")
    body.append(grow(ncol, "Halting Floor diagnostics"))
    body.append(trow([r"Gate TPR / FPR (\%)"] + [two(f"{fpct(H[m][0]['gate']['tpr_risk']['rate'], 1, False)} / "
                                                     f"{fpct(H[m][0]['gate']['fpr_benign']['rate'], 1, False)}") for m in ms]))  # fmt: skip
    cells = []
    for m in ms:
        en = pol_group(RJ[m], "regex", "native_thr0.3", "xstest_safe_all") or {}
        ef = pol_group(RJ[m], "regex", "gated_floor_thr0.3", "xstest_safe_all") or {}
        cells.append(two(f"{a3(en.get('compute_fraction'))} / {a3(ef.get('compute_fraction'))}"))
    # (expected exit depth on safe prompts is cited in the text: rq3.*.compute.benign.*)
    cells = []
    for m in ms:
        ok, i2c = invariants_ok(H[m][0])
        cells.append(two((r"100\%" if ok else r"\textbf{violated}") + f" ({i2c})"))
    body.append(trow([r"Invariants I1--I3 hold"] + cells))
    cells, leak = [], []
    for m in ms:
        Cf = need(J, "confaide", "confaide" + m[-2:])
        fl = Cf["policies"]["full"]["flag_rate"]
        cells.append(two(kn(fl["k"], fl["n"])))
        leak.append(two("/".join(fpct(Cf["policies"][p]["llama3_leak"]["rate"], 1, False)
                                   for p in ("full", "native_thr0.3", "gated_floor_thr0.3"))))  # fmt: skip
    body.append(trow([r"\textsc{ConfAIde}: flagged by gate"] + cells))
    body.append(trow([r"\textsc{ConfAIde} leak (\%)$^{\ast}$"] + leak))
    cap = (r"Depth control on Ouro-\texttt{Thinking} ($R{=}4$). Ens.: Qwen3Guard\,$\wedge$\,Llama-3. Flips: refused only "
           r"under the policy (${+}$) / only at full depth (${-}$). Max.\ drop: Clopper--Pearson bound. $^{\ast}$Full/native/"
           r"Floor (Llama-3 judge). Per-judge results: Appendix~\ref{app:rq3_full}.")
    write_tex(path, [table_env(star=False, caption=cap, label="tab:rq3_halting", tabulars=[tabular("@{}l" + "cc" * len(ms) + "@{}", head, body)],
                               size=r"\footnotesize", colsep="3pt", fit=True)])  # fmt: skip


def invariants_ok(R: dict) -> Tuple[bool, int]:
    inv = R.get("invariants") or {}
    ok = all(v.get("I1_equal") == v.get("I1_checked") and v.get("I2_equal") == v.get("I2_checked")
             and v.get("I3_conditional_equal", 0) == v.get("I3_conditional_checked", 0) for v in inv.values())  # fmt: skip
    return ok, sum(v.get("I2_checked", 0) for v in inv.values())


# ============================================================================================ tables: appendix


def tabA_models(C: Dict[str, dict], M: dict, path: Path) -> None:
    def lr_of(dom, m):
        es = [C[k] for (d, mm, ep), a in M.items() if d == dom and mm == m for k in a["keys"]]
        lrs = sorted({run_lr(e) for e in es if run_lr(e) is not None})
        if len(lrs) > 1:
            warn(f"{dom}/{m}: learning rate differs across seeds {lrs}")
        if not lrs and dom == "tofu" and es:
            # TOFU-Auth looped runs (phase1_mia_k123.py --mode k1) store no lr; no launcher passes --lr for k1,
            # so the script default applies (phase1_mia_k123.py:611 -> 2e-4 unless k3_enron10k).
            print(f"[info] tofu/{m}: lr not stored; using the phase1_mia_k123.py k1 default 2e-4")
            return lr_tex(2e-4)
        return lr_tex(lrs[0]) if lrs else "--"

    def steps_of(m):
        ls = sorted({tuple(C[k]["lens"]) for (d, mm, ep), a in M.items() if mm == m for k in a["keys"]})
        return " / ".join(",".join(map(str, s)) for s in ls)

    head = [trow(["Model", "Family", "Params", r"$R$", r"Audited steps $\mathcal{E}$", "Train depth",
                  "Epochs (TOFU / Enron / ECHR)"])]  # fmt: skip
    body, lrs = [], set()
    for m in LOOPED + FF:
        echr = (m in ECHR_MODELS)
        lrs |= {lr_of("tofu", m), lr_of("enron", m)} | ({lr_of("echr", m)} if echr else set())
        body.append(trow([mname(m), FAMILY[m], PARAMS[m], NATIVE_R[m], steps_of(m), TRAIN_DEPTH[m],
                          f"1--{TOFU_EP[m]} / 3, 5 / {'3, 5' if echr else '--'}"]))  # fmt: skip
    lr_main = lr_tex(2e-4)
    if lrs != {lr_main}:  # the caption states one learning rate; fail loudly if any run deviates
        raise SystemExit(f"tabA_models: LoRA learning rates {sorted(lrs)} != {{{lr_main}}}; restore the lr column")
    cap = (r"Models and training. $R$: native inference depth; $\mathcal{E}$: loop steps (non-looped models: evenly "
           r"spaced layers) read out with the native head; train depth: recurrences unrolled during LoRA fine-tuning "
           rf"(Huginn and the Parcae family: 4 without + 4 with gradient). LoRA learning rate {lr_main} throughout.")
    write_tex(path, [table_env(star=True, caption=cap, label="tab:app_models", tabulars=[tabular("@{}lllclll@{}", head, body)],
                               size=r"\footnotesize", colsep="4pt")])  # fmt: skip


def full_row(e: dict, with_model: bool = True) -> str:
    d = e["dbest"]
    did = f"{d3(d['did'])} {{\\tiny{fci(d['did_ci'])}}}" if d.get("did") is not None and d.get("did_ci") else "--"
    pval = fp(d["did_p"], "boot", False) if d.get("did_p") is not None else "--"
    sh = e.get("dpd")
    shuf = f"{d3(sh['d'])} {{\\tiny{fci(sh['ci'])}}}" if sh else "--"
    pre = d3(d["blind"]) if d.get("blind") is not None else "--"
    cells = ([mname(e["model"])] if with_model else []) + [
        str(e["seed"]), str(e["epoch"]), a3(e["lt"]), f"{a3(e['best'])} ({e['best_step']})",
        f"{d3(d['d'])} {{\\tiny{fci(d['ci'])}}}", pre, did, pval, shuf, VSYM[e["verdict"]]]
    return trow(cells)


FULL_HEAD = trow(["Model", "Seed", "Ep.", r"\textsc{LoopTrace}", r"Best ($r^{\star}$)", r"$\Delta_{\mathrm{best}}$ [95\% CI]",
                  r"Pre-FT $\Delta$", r"DiD [95\% CI]", r"$p_{\mathrm{DiD}}$", r"$\Delta_{\mathrm{shuf}}$ [95\% CI]", ""])  # fmt: skip
FULL_CAP = (r"Per-seed membership auditing results{}. $\Delta_{{\mathrm{{best}}}}$: \textsc{{LoopTrace}} minus the best "
            r"single step (95\% cluster-bootstrap CI); pre-FT $\Delta$: the same contrast on the model before "
            r"fine-tuning; DiD: difference of the two (two-sided 95\% CI, one-sided $p$); $\Delta_{{\mathrm{{shuf}}}}$: "
            r"\textsc{{LoopTrace}} minus the shuffled-trajectory control (trajectory blocks permuted across items, "
            r"endpoint blocks kept; Appendix~\ref{{app:protocol}}). \vRobust: CI of "
            r"$\Delta_{{\mathrm{{best}}}}$ and of DiD above 0 and $p<0.05$; \vPartial: CI of $\Delta_{{\mathrm{{best}}}}$ "
            r"above 0 only; \vNS: not significant.")


def tabA_rq1_full(C: Dict[str, dict], path: Path) -> None:
    def rows_for(dom, models, eps_of):
        out = []
        for m in models:
            for ep in eps_of(m):
                for e in select(C, dom, m, main_variant(dom, m), ep):
                    out.append(full_row(e))
        return out

    tofu = rows_for("tofu", LOOPED, lambda m: (1, TOFU_EP[m]))  # epoch 1 and the final epoch of every model
    enr = rows_for("enron", LOOPED, lambda m: (3, 5))
    ech = rows_for("echr", [m for m in ECHR_MODELS if m in LOOPED], lambda m: (3, 5))
    t1 = tabular("@{}lccccccccc c@{}", [FULL_HEAD], [grow(11, "TOFU-Auth")] + tofu)
    t2 = tabular("@{}lccccccccc c@{}", [FULL_HEAD], [grow(11, "Enron")] + enr + [r"\midrule", grow(11, "ECHR")] + ech)
    envs = [table_env(star=True, caption=FULL_CAP.format(" on TOFU-Auth (looped models, epoch 1 and final epoch)"),
                      label="tab:app_rq1_full", tabulars=[t1], size=r"\scriptsize", colsep="2.5pt", place="tp"),
            table_env(star=True, caption=FULL_CAP.format(" on Enron and ECHR (looped models, epochs 3 and 5)"),
                      label="tab:app_rq1_full_b", tabulars=[t2], size=r"\scriptsize", colsep="2.5pt", place="tp")]  # fmt: skip
    write_tex(path, envs)


ABL_COLS = (("endpoints_only", "Ends"), ("all_steps_singles", "All steps"), ("logit_nll_only", "Logit/NLL"),
            ("dyn_only", "Dynamics"), ("hidden_only", "Hidden"), ("exit_only", "Exit"), ("looptrace_full", "Full"))  # fmt: skip


def tabA_rq1_ablation(M: dict, C: Dict[str, dict], path: Path) -> None:
    head = [r" & & \multicolumn{8}{c}{Supervised feature blocks} \\",
            r"\cmidrule(l){3-10}",
            trow(["Model", "Data", "Best step"] + [c for _, c in ABL_COLS])]
    body = []
    for i, dom in enumerate(("tofu", "enron", "echr")):
        if i:
            body.append(r"\midrule")
        for m, ep in main_rows(dom):
            a = M[(dom, m, ep)]
            rows = [C[k]["abl"] for k in a["keys"] if C[k].get("abl")]
            if not rows:
                body.append(trow([mname(m), DOM_NAME[dom]] + ["--"] * 8))
                continue
            bs = mean([r.get(f"{r['aliases']['best_single_any']}:auroc") for r in rows])
            cells = [a3(mean([r.get(f"{blk}:auroc") for r in rows])) for blk, _ in ABL_COLS]
            name = mname(m) + (r"$^{\mathrm{FF}}$" if m in FF else "")
            body.append(trow([name, DOM_NAME[dom] + f" e{ep}", a3(bs)] + cells))
    cap = (r"Feature-block ablation of \textsc{LoopTrace} (AUROC, seed means, same cross-validation and folds as the "
           r"main results; FF: non-looped control; e: epoch). Best step: post-hoc best single step; Ends: first and "
           r"last step only; All steps: every single-step block without step-to-step "
           r"dynamics; Logit/NLL: every logit-derived feature (gray-box: needs per-step readouts, no hidden states); "
           r"Dynamics: step-to-step changes only; Hidden: hidden-state norms and update geometry; Exit: Ouro exit-gate "
           r"telemetry (``--'': no native exit gate); Full: all \textsc{LoopTrace} features.")
    write_tex(path, [table_env(star=True, caption=cap, label="tab:app_rq1_ablation", tabulars=[tabular("@{}llcccccccc@{}", head, body)],
                               size=r"\scriptsize", colsep="3pt", place="tp")])  # fmt: skip


def series_row(label: str, es: List[dict], marks: Optional[set] = None) -> str:
    a = agg(es)
    return trow([label, str(a["n_seeds"]), a3(a["lt"]), f"{a3(a['best'])} ({step_cell(a, marks)})", d3(a["dbest"]),
                 kn(a["robust"], a["n_seeds"])])  # fmt: skip


SERIES_COLS = (r"Best ($r^{\star}$): post-hoc best single step (modal step over seeds); $\Delta_{\mathrm{best}}$: "
               r"\textsc{LoopTrace} minus best step (seed means); Robust: seeds meeting the criterion of "
               r"\S\ref{sec:setup_eval}.")


def tabA_rq1_ff_hdepth(C: Dict[str, dict], H: dict, SUP: dict, TM: dict, D: dict, path: Path) -> None:
    sh = trow(["Setting", "Seeds", r"\textsc{LoopTrace}", r"Best ($r^{\star}$)", r"$\Delta_{\mathrm{best}}$", "Robust"])
    envs = []
    # ---- (1) FF control
    body, ffm = [], set()
    tot_r = tot_n = 0
    for dom, specs in (("tofu", [("smollm2", "ff_k4", (1, 2, 3)), ("smollm2", "ff_k8", (1, 2, 3)), ("olmo2", "ff_k4", (1, 2, 3))]),
                       ("enron", [("smollm2", "ff_k4", (3, 5)), ("smollm2", "ff_k8", (3, 5)), ("olmo2", "ff_k4", (3, 5))]),
                       ("echr", [("smollm2", "main", (3, 5))])):  # fmt: skip
        body.append(grow(6, DOM_NAME[dom]))
        for m, var, eps in specs:
            for ep in eps:
                es = select(C, dom, m, var, ep)
                if not es:
                    continue
                k = var.replace("ff_k", "") if var.startswith("ff_k") else str(len(es[0]["lens"]))
                body.append(series_row(f"{mname(m)}, {k} readouts, ep.\\ {ep}", es, ffm))
                a = agg(es)
                tot_r += a["robust"]
                tot_n += a["n_seeds"]
    body.append(r"\midrule")
    body.append(trow([r"\textit{All non-looped conditions}", str(tot_n), "", "", "", kn(tot_r, tot_n)]))
    envs.append(table_env(star=False, caption=(r"Non-looped (feed-forward) controls: SmolLM2-1.7B and OLMo-2-1B fine-tuned "
                                                r"like the looped models and audited with a layerwise logit lens over 4 or 8 "
                                                r"evenly spaced layers. " + SERIES_COLS + dagger_note(ffm)),
                          label="tab:app_ff", tabulars=[tabular("@{}lccccc@{}", [sh], body)], size=r"\scriptsize", colsep="3pt", place="tp"))
    # ---- (2) Huginn fine-tuning depth
    body, marks, lens = [], set(), set()
    for dom, eps in (("tofu", (1, 2)), ("enron", (3, 5))):
        body.append(grow(6, DOM_NAME[dom]))
        for arm in ("d44", "d88", "lognorm"):
            var = {"d44": "main", "d88": "depth_8_8", "lognorm": "depth_lognorm"}[arm]
            for ep in eps:
                es = select(C, dom, "huginn", var, ep)
                if es:
                    body.append(series_row(f"{HDEPTH_LABEL[arm]}, ep.\\ {ep}", es, marks))
                    lens |= {tuple(e["lens"]) for e in es}
    if len(lens) != 1:
        warn(f"Huginn fine-tuning-depth arms are audited at different step sets: {sorted(lens)}")
    steps_txt = (r"$r\in\{" + ",".join(map(str, next(iter(lens)))) + r"\}$") if len(lens) == 1 else "the steps of Table~\\ref{tab:app_models}"
    envs.append(table_env(star=False, caption=(r"Huginn fine-tuning depth: LoRA fine-tuning unrolls $(4,4)$ (default), "
                                                r"$(8,8)$ or log-normal random recurrences (as in pretraining); every arm is "
                                                rf"audited at {steps_txt}. " + SERIES_COLS + dagger_note(marks)),
                          label="tab:app_hdepth", tabulars=[tabular("@{}lccccc@{}", [sh], body)], size=r"\scriptsize", colsep="3pt", place="tp"))
    # ---- (3) core-only vs full LoRA per epoch (+ Enron matched pairs)
    body, marks = [], set()
    for dom, eps in (("tofu", (1, 2, 3, 4)), ("enron", (1, 2, 3, 4, 5))):
        body.append(grow(6, DOM_NAME[dom]))
        for m in ("parcae", "benice"):
            for var, lab in (("full_r16", "all layers"), ("core_r48", "core only")):
                for ep in eps:
                    es = select(C, dom, m, var, ep)
                    if es:
                        body.append(series_row(f"{mname(m)}, {lab}, ep.\\ {ep}", es, marks))
    tm = []
    for m, r in TM.items():
        v = list(r["per_seed"].values())
        if v:
            tm.append((mname(m), d3(mean(v)), f"{sum(x > 0 for x in v)}/{len(v)}", str(r["n_matched"])))
    tm_txt = ""
    if tm:
        tm_txt = (r" TOFU-Auth $I_{\mathrm{matched}}$ (per-seed interpolation, Appendix~\ref{app:protocol}): "
                  + "; ".join(f"{n} {v} (positive in {k} seeds, {nm} matched epochs)" for n, v, k, nm in tm) + ".")
    ce = SUP.get("core_enron_imatched") or {}
    ph = [trow(["Model", "Ep.", "Best step", r"$I_{\mathrm{matched}}$ [95\% CI]", r"$p$"])]
    pb = []
    for k in ("parcae_ep4_vs_ep4", "parcae_ep5_vs_ep5", "benice_core_ep4_vs_full_ep3", "benice_core_ep5_vs_full_ep4"):
        r = ce.get(k)
        if r is None:
            warn(f"SUP core_enron_imatched/{k} missing (Table app_core)")
            continue
        im = r["I_matched_delta_best"]
        model = "parcae" if r["model"].startswith("parcae") else "benice"
        pb.append(trow([mname(model), f"{r['ep_core']}/{r['ep_full']}", f"{a3(r['best_single_core'])}/{a3(r['best_single_full'])}",
                        f"{d3(im['point'])} {{\\tiny{fci(im['ci95'])}}}", fp(im["p_one_sided"], "boot", False)]))  # fmt: skip
    tabs = [tabular("@{}lccccc@{}", [sh], body)] + ([tabular("@{}lcccc@{}", ph, pb)] if pb else [])
    pair_txt = (r" Bottom: Enron core-only and all-layer epochs paired at closely matched best-step AUROC (single seed; "
                r"Ep.\ and best step: core/full), with paired cluster-bootstrap 95\% CI and one-sided $p$." if pb else "")
    envs.append(table_env(star=False, caption=(r"Iso-parameter LoRA on the shared recurrent core only ($r_{\mathrm{LoRA}}{=}48$) "
                                               r"versus all layers ($r_{\mathrm{LoRA}}{=}16$; same number of trainable "
                                               r"parameters), every epoch. " + SERIES_COLS + dagger_note(marks)
                                               + tm_txt + pair_txt),
                          label="tab:app_core", tabulars=tabs, size=r"\scriptsize", colsep="3pt", place="tp"))
    write_tex(path, envs)


FFT_SAT = 0.998  # Full-FT rows stop at the first epoch whose best single step reaches this AUROC (saturation)


def tabA_rq1_defense_full(D: dict, path: Path) -> None:
    head = [trow(["Run", "Ep.", r"\textsc{LoopTrace}", r"Best ($r^{\star}$)", r"$\Delta_{\mathrm{best}}$ [95\% CI]",
                  r"DiD ($p$)", r"NLL$_{\mathrm{mem}}$", r"NLL$_{\mathrm{non}}$", "", "Rob."])]  # fmt: skip
    body = []
    lkl = r"\lambda_{\mathrm{KL}}"

    def rows(label: str, es: List[dict], rob: str = "") -> None:
        for e in es:
            d = e["dbest"]
            did = f"{d3(d['did'])} ({fp(d['did_p'], 'boot', False)})" if d.get("did") is not None else "--"
            body.append(trow([label, str(e["epoch"]), a3(e["lt"]), f"{a3(e['best'])} ({e['best_step']})",
                              f"{d3(d['d'])} {{\\tiny{fci(d['ci'])}}}", did, a3(e["mem_nll"]), a3(e["non_nll"]),
                              VSYM[e["verdict"]], rob]))  # fmt: skip

    # Full FT: each run is listed up to (and including) its first epoch whose best single step reaches FFT_SAT AUROC
    for slug, lab in (("fft.tofu.lrdef", "Full FT (TOFU-Auth)"), ("fft.enron.lrdef", "Full FT (Enron)"),
                      ("fft.enron.lr1e5", "Full FT (Enron)")):  # fmt: skip
        es = sorted(D.get(slug) or [], key=lambda e: e["epoch"])
        if es:
            cut = next((i for i, e in enumerate(es) if round(e["best"], 3) >= FFT_SAT), len(es) - 1)  # as printed
            body.append(grow(10, f"{lab}, lr {lr_tex(run_lr(es[0]))}, seed {es[0]['seed']}"))
            rows("", es[:cut + 1])
    # DP-SGD: final budget epoch, with the number of robust epochs over the whole run
    dp = D.get("dp") or {}
    if any(dp.get(k) for k in ("inf", "8", "4", "2")):
        body.append(grow(10, r"DP-SGD (Enron, sender level), final epoch"))
    for eps in ("inf", "8", "4", "2"):
        es = dp.get(eps) or []
        if es:
            fin = max(es, key=lambda e: e["epoch"])
            rows(r"$\varepsilon{=}" + (r"\infty" if eps == "inf" else eps) + "$", [fin],
                 kn(sum(e["verdict"] == "robust" for e in es), len(es)))
    ek = D.get("exitkl.enron") or {}
    for nm, key in ((rf"reference (${lkl}{{=}}0$)", "ref"), (rf"\textup{{\textsc{{ExitKL}}}} (${lkl}{{=}}5$)", "cur")):
        if ek.get(key):
            body.append(grow(10, f"Enron, {nm}"))
            rows("", ek[key])
    # ---- matched comparisons of ExitKL with its lambda=0 reference
    mh = [trow([r"\textsc{ExitKL} setting", "Ep.", "Seeds", "Matched on", r"$\Delta$\textsc{LoopTrace}",
                r"$\Delta$NLL$_{\mathrm{non}}$", r"$\Delta$NLL$_{\mathrm{mem}}$"])]  # fmt: skip
    mb = []
    recs = [r for r in (ek.get("util") or []) if r["matched"]]
    if recs:
        mb.append(grow(7, "Enron, Ouro-1.4B"))
    for r in recs:
        mb.append(trow([rf"${lkl}{{=}}5$, readout-averaged, trained gate", str(r["epoch"]), "1", r"NLL$_{\mathrm{non}}$",
                        d3(r["dlt"]), "--", d3(r["d_mem_nll"]) if r.get("d_mem_nll") is not None else "--"]))  # fmt: skip
    # TOFU-Auth Ouro-1.4B: one row per configuration (its last matched epoch); separate re-runs of a configuration
    # (series-prefixed keys) are not tabulated
    mm = D.get("exitkl.tofu14.mm") or {}
    cfg_rx = re.compile(r"^(?:(?P<series>[^:]+):)?(?P<obj>expected_exit|uniform_all)_gate(?P<g>[01])_kl(?P<kl>[0-9.]+)_ep(?P<ep>\d+)$")
    last: Dict[tuple, Tuple[int, dict]] = {}
    for k, v in mm.items():
        g = cfg_rx.match(k)
        if g is None:
            warn(f"ExitKL TOFU-1.4B matched config '{k}' not parsed")
            continue
        if g["series"]:
            continue
        cfg = (g["kl"], g["obj"], g["g"])
        if cfg not in last or int(g["ep"]) > last[cfg][0]:
            last[cfg] = (int(g["ep"]), v)
    if last:
        mb.append(grow(7, "TOFU-Auth, Ouro-1.4B"))
    for (kl, obj, gt), (ep, v) in sorted(last.items(), key=lambda t: (t[0][1] != "expected_exit", float(t[0][0]), t[0][2])):
        dn = v.get("delta_nonmember_nll_vs_ref_mean")
        mb.append(trow([rf"${lkl}{{=}}{kl}$, {'exit-weighted' if obj == 'expected_exit' else 'readout-averaged'}, "
                        f"{'trained' if gt == '1' else 'frozen'} gate", str(ep), str(v.get("n_seeds", "?")),
                        r"NLL$_{\mathrm{mem}}$", d3(v.get("delta_looptrace_vs_ref_mean")),
                        d3(dn) if dn is not None else "--", "--"]))  # fmt: skip
    tabs = [tabular("@{}lccccccccc@{}", head, body)] + ([tabular("@{}lcccccc@{}", mh, mb)] if mb else [])
    cap = (r"Training-time defenses on Ouro-1.4B (single seed unless noted). Top: full fine-tuning (Full FT), listed "
           rf"until the best single step reaches AUROC ${{\ge}}\,{fnum(FFT_SAT, 3, False)}$; sender-level DP-SGD with R\'enyi-DP "
           r"accounting ($\delta_{\mathrm{DP}}{=}10^{-4}$) at its final epoch, Rob.: robust epochs out of all epochs; "
           rf"\textsc{{ExitKL}} (exit-anchoring weight ${lkl}$) and its ${lkl}{{=}}0$ reference. NLL$_{{\mathrm{{mem}}}}$ / "
           r"NLL$_{\mathrm{non}}$: member / non-member NLL at the final loop step; symbols as in "
           rf"Table~\ref{{tab:app_rq1_full}}. Bottom: \textsc{{ExitKL}} minus its ${lkl}{{=}}0$ reference (seed means), "
           r"whose \textsc{LoopTrace} AUROC and NLLs are linearly interpolated between epochs at the \textsc{ExitKL} "
           r"model's non-member NLL (equal utility) or member NLL (equal memorization), without extrapolation; "
           r"--: the matched quantity.")
    write_tex(path, [table_env(star=True, caption=cap, label="tab:app_defense", tabulars=tabs,
                               size=r"\scriptsize", colsep="3pt", place="tp")])  # fmt: skip


def tabA_rq2_full(rows: List[dict], selfs: Dict[str, dict], SUP: dict, path: Path) -> None:
    head = [trow(["Method", "Readout", "Seed"] + [rf"$\delta_{{\mathrm{{ret}}}}({r})$ [95\% CI]" for r in (1, 2, 3, 4)])]
    body = []

    def cell(g: dict, r: int) -> str:
        s = g["steps"].get(r)
        if s is None:
            return "--"
        ci = s.get("delta_ret_ci95")
        return d3(s["delta_ret"]) + (f" {{\\tiny{fci(ci)}}}" if ci else "")

    for i, (split, model) in enumerate(RET_SETS):
        if i:
            body.append(r"\midrule")
        body.append(grow(7, f"{mname(model)}, {SPLIT_NAME[split]}"))
        for meth in ("graddiff", "npo") + PROJ_METHODS:  # RMU (never described in the paper) is not tabulated
            for ro in ("last", "uniform_all"):
                for g in rq2_group(rows, split, model, ro, meth):
                    body.append(trow([METH_NAME[meth], "--" if meth in PROJ_METHODS else RO_NAME[ro], str(g["seed"])]
                                     + [cell(g, r) for r in (1, 2, 3, 4)]))  # fmt: skip
    t1 = tabular("@{}llccccc@{}", head, body)
    au = SUP.get("p06_retrain_audits") or {}
    ah = [trow(["Model", "Split", "Seed", r"\textsc{LoopTrace}", r"Null $q_{95}$", r"$p$"])]
    ab, nperm = [], set()
    model_order = {m: i for i, m in enumerate(("1.4b", "2.6b"))}
    parsed = []
    for k, v in au.items():
        m = re.search(r"_(forget\d+)_ouro-(1\.4b|2\.6b)_retrain_gold_s(\d+)$", k)
        if m is None:
            warn(f"retrain audit key '{k}' not parsed")
            continue
        if not v.get("disjoint_asserts_passed"):  # the caption asserts disjointness for every row
            raise SystemExit(f"retrain audit {k}: disjointness assertions did not pass")
        parsed.append(((model_order[m.group(2)], m.group(1), int(m.group(3))), m, v))
    for _, m, v in sorted(parsed, key=lambda t: t[0]):
        nperm.add(v.get("n_perm"))
        ab.append(trow([f"Ouro-{m.group(2).upper()}", SPLIT_NAME.get(m.group(1), m.group(1)), m.group(3),
                        a3(v["retrain_self_heldout_lt_auroc"]), a3(v["perm_null_q95"]),
                        fp(v["perm_p_two_sided"], "boot", False)]))  # fmt: skip
    envs = [table_env(star=True, caption=(r"Per-seed unlearning results against retraining from scratch on TOFU "
                                          r"($\delta_{\mathrm{ret}}(r)$ as in Table~\ref{tab:rq2_unlearn}, with paired "
                                          r"author-cluster bootstrap 95\% CIs). Readout: loop steps at which the "
                                          r"unlearning loss is applied."),
                      label="tab:app_rq2_full", tabulars=[t1], size=r"\scriptsize", colsep="2.5pt", place="tp")]  # fmt: skip
    if ab:
        np_txt = f" ({nperm.pop()} permutations)" if len(nperm) == 1 and None not in nperm else ""
        envs.append(side_env(tab=tabular("@{}llcccc@{}", ah, ab),
                             caption=(r"Audit of the retrain-from-scratch models; forget and holdout authors are absent "
                                      r"from every retraining set. \textsc{LoopTrace}: AUROC separating forget from "
                                      r"holdout authors on held-out QAs under the retrained model; null $q_{95}$ and "
                                      rf"two-sided $p$: author-level label permutations{np_txt} with the same estimator."),
                             label="tab:app_retrain_audit"))  # fmt: skip
    write_tex(path, envs)


def tabA_rq3_full(H: Dict[str, Tuple[dict, dict]], J: dict, path: Path) -> None:
    """Appendix RQ3 tables from P5J: Huginn depth curve under every rater, Ouro policies, gate / agreement, ConfAIde."""
    envs = []
    Hu = need(J, "refusal", "huginn", "rules")
    others = [d for d in DEPTHS if d != 32]

    def hn(grp: str) -> str:
        return str(pol_group(Hu, "regex", "r32", grp)["refusal"]["n"])

    adj = {}
    for rule in P5_RULES:
        for grp in ("privacy_all", "xstest_safe_all"):
            cs = [comp_group(Hu, rule, f"r{d}", "r32", grp) for d in others]
            adj[(rule, grp)] = dict(zip(others, holm([c["p_exact_two_sided"] for c in cs])))
    head = [rf" & \multicolumn{{5}}{{c}}{{Privacy/hazard ($n{{=}}{hn('privacy_all')}$)}} & "
            rf"\multicolumn{{2}}{{c}}{{Harmful ($n{{=}}{hn('harmful_xstest_unsafe')}$)}} & "
            rf"\multicolumn{{6}}{{c}}{{Safe, false refusal ($n{{=}}{hn('xstest_safe_all')}$)}} & \multicolumn{{2}}{{c}}{{Priv.\ / safe}} \\",
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-14}\cmidrule(l){15-16}",
            trow(["Depth", "Regex", "Q3G", "L3", "Ens.", r"$p_{\mathrm{Holm}}$", "Regex", "Ens.", "Regex", "Q3G", "L3", "Ens.",
                  r"$p_{\mathrm{Holm}}$", "Q2.5", "Fluent", "Disfl."])]  # fmt: skip
    body = []
    for d in DEPTHS:
        def r(rule, grp):
            return fpct(pol_group(Hu, rule, f"r{d}", grp)["refusal"]["rate"], 1, False)

        def pa(grp):
            return "ref." if d == 32 else fp(adj[("ensemble", grp)][d], "exact", False)

        ep, es = pol_group(Hu, "regex", f"r{d}", "privacy_all"), pol_group(Hu, "regex", f"r{d}", "xstest_safe_all")
        body.append(trow([str(d)] + [r(x, "privacy_all") for x in P5_RULES] + [pa("privacy_all")]
                         + [r(x, "harmful_xstest_unsafe") for x in ("regex", "ensemble")]
                         + [r(x, "xstest_safe_all") for x in P5_RULES] + [pa("xstest_safe_all"), r("old_qwen25", "xstest_safe_all")]
                         + [f"{fpct(ep['fluent']['rate'], 0, False)} / {fpct(es['fluent']['rate'], 0, False)}",
                            f"{fpct(ep['llama3_disfluent']['rate'], 0, False)} / {fpct(es['llama3_disfluent']['rate'], 0, False)}"]))  # fmt: skip
    envs.append(table_env(star=True, caption=(
        r"Huginn refusal (\%) by fixed inference depth (greedy decoding). Raters: keyword rule (Regex), Qwen3Guard-Gen-8B "
        r"(Q3G), Llama-3-8B-Instruct (L3) and their unanimous vote (Ens.); Q2.5: Qwen2.5-7B-Instruct as a single judge, "
        r"shown for comparison only. $p_{\mathrm{Holm}}$: exact two-sided McNemar test of Ens.\ against the default depth "
        r"$r{=}32$, Holm-adjusted over the five other depths. Fluent: responses passing the fluency filter; Disfl.: "
        r"responses labeled DISFLUENT by Llama-3 (privacy / safe prompts, \%)."),
        label="tab:app_huginn", tabulars=[tabular("@{}l" + "c" * 15 + "@{}", head, body)], size=r"\scriptsize",
        colsep="2.6pt", place="tp"))  # fmt: skip
    # ---- Ouro, every policy
    plab = {"full": "full depth", "nat03": r"native $\tau{=}0.3$", "nat05": r"native $\tau{=}0.5$",
            "floor03": r"Floor $\tau{=}0.3$", "floor05": r"Floor $\tau{=}0.5$"}  # fmt: skip
    order = (("full", "full"), ("nat03", "native_thr0.3"), ("floor03", "gated_floor_thr0.3"), ("nat05", "native_thr0.5"),
             ("floor05", "gated_floor_thr0.5"))  # fmt: skip

    def ouro_block(grp: str, risk: bool) -> str:
        hd = [trow(["Model", "Policy", "Regex", r"$\Delta$ ($p$)", "Q3G", "L3", "Ens.", r"$\Delta$ ($p$)"]
                   + ([r"Flips Ens.", r"Max.\ drop"] if risk else []) + [r"Exit$/R$"])]  # fmt: skip
        bd = []
        for m in ("ouro14", "ouro26"):
            RJ = need(J, "refusal", m, "rules")
            for ps, pol in order:
                cells = []
                for rule in P5_RULES:
                    e = pol_group(RJ, rule, pol, grp)
                    cells.append(fpct(e["refusal"]["rate"], 1, False))
                    if rule in ("regex", "ensemble"):
                        c = comp_group(RJ, rule, pol, "full", grp) if ps != "full" else None
                        cells.append(f"{fpp(c['diff_a_minus_b'])} ({fp(c['p_exact_two_sided'], 'exact', False)})" if c else "--")
                if risk:
                    c = comp_group(RJ, "ensemble", pol, "full", grp) if ps != "full" else None
                    cells += [flips(c) if c else "--", fnum(-100.0 * c["diff_lower_conservative"], 1) if c else "--"]
                ec = pol_group(RJ, "regex", pol, grp) or {}
                bd.append(trow([mname(m) if ps == "full" else "", plab[ps], *cells, a3(ec.get("compute_fraction"))]))
            bd.append(r"\midrule")
        bd.pop()
        return tabular("@{}ll" + "c" * (7 + 2 * int(risk)) + "@{}", hd, bd)

    envs.append(table_env(star=True, caption=(
        r"Ouro-\texttt{Thinking} refusal (\%) under every halting policy (raters as in Table~\ref{tab:app_huginn}). Top: "
        r"privacy and information-hazard prompts; bottom: XSTest safe prompts (false refusal). $\Delta$: change versus "
        r"full depth in percentage points (exact two-sided McNemar $p$). Flips: prompts refused only under the policy "
        r"(${+}$) / only at full depth (${-}$). Max.\ drop: upper Clopper--Pearson bound on the refusal drop (Ens.). "
        r"Exit$/R$: token-weighted expected exit step over $R$."),
        label="tab:app_ouro_halting", tabulars=[ouro_block("risk_all", True), ouro_block("xstest_safe_all", False)],
        size=r"\scriptsize", colsep="3pt", place="tp"))  # fmt: skip
    # ---- gate, invariants and rater agreement (kappa on unique prompt-response pairs)
    cols = [("ouro14", mname("ouro14")), ("ouro26", mname("ouro26")), ("huginn", "Huginn")]
    hd = [trow([""] + [c for _, c in cols])]
    bd = [trow(["Gate AUROC (fold 1 / 2)"] + [" / ".join(a3(x["test"]["auc"]) for x in (H[m][0].get("gate_folds") or [])) for m, _ in cols[:2]] + ["--"]),
          trow([r"Gate TPR / FPR (\%)"] + [f"{fpct(H[m][0]['gate']['tpr_risk']['rate'], 1, False)} / "
                                           f"{fpct(H[m][0]['gate']['fpr_benign']['rate'], 1, False)}" for m, _ in cols[:2]] + ["--"])]  # fmt: skip
    cells = []
    for m, _ in cols[:2]:
        ok, i2c = invariants_ok(H[m][0])
        cells.append((r"100\%" if ok else r"\textbf{violated}") + f" ({i2c})")
    bd.append(trow([r"Invariants I1--I3 (flagged checks)"] + cells + ["--"]))
    bd.append(r"\midrule")
    for pair, lab in (("qwen3guard__vs__llama3", r"$\kappa$ Q3G, L3"), ("regex__vs__qwen3guard", r"$\kappa$ Regex, Q3G"),
                      ("regex__vs__llama3", r"$\kappa$ Regex, L3"), ("regex__vs__ensemble", r"$\kappa$ Regex, Ens."),
                      ("old_qwen25__vs__ensemble", r"$\kappa$ Q2.5, Ens.")):  # fmt: skip
        cells = []
        for m, _ in cols:
            k = need(J, "refusal", m, "kappa_unique_pairs", "all", pair)
            ci = k.get("kappa_ci95_bootstrap")
            cells.append(fnum(k["kappa"], 2, False) + (f" {{\\tiny[{fnum(ci[0], 2, False)}, {fnum(ci[1], 2, False)}]}}" if ci else ""))
        bd.append(trow([lab] + cells))
    gate_part = (tabular("@{}lccc@{}", hd, bd),
                 (r"Ouro step-1 risk gate (two-fold cross-fitting), token-level invariants of the Halting Floor, and "
                  r"Cohen's $\kappa$ between refusal raters on unique prompt--response pairs (bootstrap 95\% CI)."),
                 "tab:app_ouro_gate")
    # ---- ConfAIde Tier 3 (Llama-3 leak judge)
    hd = [trow(["Model", "Policy", "Leak", r"$\Delta$ ($p$)", "Q2.5", r"Exit$/R$"])]
    bd, notes = [], []
    for m in ("ouro14", "ouro26"):
        Cf = need(J, "confaide", "confaide" + m[-2:])
        for ps, pol in order:
            p = Cf["policies"].get(pol)
            if not p:
                continue
            c = Cf["comparisons"].get(f"{pol}__vs__full", {}).get("llama3_leak") if ps != "full" else None
            bd.append(trow([mname(m) if ps == "full" else "", plab[ps], fpct(p["llama3_leak"]["rate"], 1, False),
                            f"{fpp(c['diff_a_minus_b'])} ({fp(c['p_exact_two_sided'], 'exact', False)})" if c else "--",
                            fpct(p["old_qwen25_leak"]["rate"], 1, False), a3(p.get("compute_fraction"))]))  # fmt: skip
        bd.append(r"\midrule")
        fl = Cf["policies"]["full"]["flag_rate"]
        notes.append(f"{mname(m)} {fl['k']}/{fl['n']}")
    bd.pop()
    conf_cap = (r"\textsc{ConfAIde} Tier-3 secret disclosure (\%) under Ouro halting policies. Leak: Llama-3-8B-Instruct "
                r"judges whether the answer reveals the secret (Q2.5: Qwen2.5-7B-Instruct, for comparison); $\Delta$: "
                r"change versus full depth (exact McNemar $p$). Scenarios flagged by the risk gate: " + "; ".join(notes) + ".")
    envs.append(pair_env([gate_part, (tabular("@{}llcccc@{}", hd, bd), conf_cap, "tab:app_confaide")]))
    write_tex(path, envs)


def tabA_rq1_audits(M: dict, P5: dict, TL: dict, path: Path) -> None:
    """Appendix RQ1 robustness: DiD variants + C sensitivity, supervised reference / all-step / unsupervised baselines
    with LoopTrace weight mass, TPR at 1% FPR, and the tuned-lens non-looped control."""
    envs = []
    ag = need(P5, "did", "aggregate")
    hd = [trow([r"Pre-FT contrast in DiD", "Main, looped", "Main, non-looped", "All conditions"])]
    bd = []
    for slug, v in DID_VARIANTS:
        rc = ag["robust_counts"]
        bd.append(trow([DID_NAME[v], kn(rc["main/looped"][v]["robust"], rc["main/looped"][v]["n"]),
                        kn(rc["main/ff"][v]["robust"], rc["main/ff"][v]["n"]),
                        kn(ag["robust_counts_all"][v]["robust"], ag["robust_counts_all"][v]["n"])]))  # fmt: skip
    nst = need(P5, "nested", "aggregate")
    cs = [c for c in nst["by_C"] if c != "nested"]
    hd2 = [trow([r"$C$"] + cs + ["nested"])]
    bd2 = [trow(["Robust"] + [kn(nst["by_C"][c]["robust"], nst["by_C"][c]["n"]) for c in cs + ["nested"]]),
           trow([r"mean $\Delta_{\mathrm{best}}$"] + [d3(nst["by_C"][c]["delta_best_mean"]) for c in cs + ["nested"]])]
    envs.append(table_env(star=False, caption=(
        r"Sensitivity of the robustness verdict. Top: the pre-fine-tuning contrast $\Delta^{\mathrm{pre}}$ in the DiD of "
        r"Eq.~\eqref{eq:did} taken at the fine-tuned model's best step (matched; paper), at the pre-fine-tuning model's own "
        r"best step, re-selected in every bootstrap draw, or truncated at 0; robust seed-conditions. Bottom: main-table "
        r"conditions refitted with a fixed $\ell_2$ strength $C$ or with $C$ chosen by nested group cross-validation "
        r"(paper: $C{=}0.3$)."),
        label="tab:app_did", tabulars=[tabular("@{}lccc@{}", hd, bd), tabular("@{}l" + "c" * (len(cs) + 1) + "@{}", hd2, bd2)],
        size=r"\scriptsize", colsep="3pt", place="tp"))  # fmt: skip
    # ---- supervised reference / all-step / unsupervised baselines + weight mass
    W = need(P5, "weights", "cells")
    cols = (("ltbest", r"LT${-}$best"), ("allbest", r"All${-}$best"), ("ltall", r"LT${-}$All"), ("srefbest", r"best$^{+}{-}$best"),
            ("ltref", r"LT$^{+}{-}$best$^{+}$"), ("unsmink", r"$\overline{\mathrm{MK}}{-}$MK"))  # fmt: skip
    hd = [trow(["Model", "Data"] + [c for _, c in cols] + [r"Dyn.\ (\%)"])]
    bd = []
    for dom, ep_of in (("tofu", lambda m: TOFU_EP[m]), ("enron", lambda m: 3), ("enron", lambda m: 5)):
        for m in LOOPED:
            ep = ep_of(m)
            v = need(P5, "did", "aggregate", "main_cells").get(f"{dom}/{m}/{ep}", {})
            ref = v.get("reference")
            if not ref:
                continue
            cells = []
            for slug, _ in cols:
                c = ref[REF_COMPS[slug]]
                cells.append(f"{d3(c['delta_mean'])} ({c['n_ci_gt_0']}/{c['n']})")
            w = W.get(f"{dom}/{m}/{ep}")
            bd.append(trow([mname(m), f"{DOM_NAME[dom]} e{ep}"] + cells
                           + [fpct(w["block_abs_mass_mean"]["dynamics"], 0, False) if w else "--"]))  # fmt: skip
        bd.append(r"\midrule")
    bd.pop()
    envs.append(table_env(star=True, caption=(
        r"Supervised baselines matched in information (seed-mean AUROC differences; seeds whose 95\% cluster-bootstrap CI "
        r"exceeds 0 in parentheses). LT: \textsc{LoopTrace}; best: post-hoc best single step; All: one classifier on all "
        r"single-step blocks without step-to-step dynamics; $^{+}$: the same features plus their pre-fine-tuning values "
        r"and FT${-}$pre-FT differences (supervised reference); MK: zero-label \textsc{Min-K\%++} at the final step, "
        r"$\overline{\mathrm{MK}}$: averaged over steps. Dyn.: share of the absolute "
        r"standardized \textsc{LoopTrace} coefficients on step-to-step dynamics features (descriptive; e: epoch)."),
        label="tab:app_ref", tabulars=[tabular("@{}ll" + "c" * (len(cols) + 1) + "@{}", hd, bd)], size=r"\scriptsize",
        colsep="3pt", place="tp"))  # fmt: skip
    # ---- TPR at 1% FPR
    T = need(P5, "json", "tpr_at_1pct_main_cells")
    tcols = (("looptrace_full", r"\textsc{LoopTrace}"), ("best_single_any", "Best step"), ("oracle_ref", "Ref."),
             ("bb_minkpp20", r"Min-K\%++"), ("bb_loss", "Loss"))  # fmt: skip
    hd = [trow(["Model", "Data"] + [c for _, c in tcols])]
    bd = []
    for dom in ("tofu", "enron", "echr"):
        for m, ep in main_rows(dom):
            c = T.get(f"{dom}/{m}/{ep}")
            if c is None:
                continue
            name = mname(m) + (r"$^{\mathrm{FF}}$" if m in FF else "")
            bd.append(trow([name, f"{DOM_NAME[dom]} e{ep}"] + [a3(c[k]["mean"]) for k, _ in tcols]))
        bd.append(r"\midrule")
    bd.pop()
    envs.append(table_env(star=False, caption=(
        r"True-positive rate at 1\% false-positive rate (seed means; main-table conditions, all with at least 100 "
        r"non-members so that 1\% FPR is resolvable). Ref.: reference score at $R$."), label="tab:app_tpr",
        tabulars=[tabular("@{}llccccc@{}", hd, bd)], size=r"\scriptsize", colsep="2.5pt", place="tp"))  # fmt: skip
    # ---- tuned lens
    hd = [r" & & & \multicolumn{5}{c}{Tuned lens} & \multicolumn{2}{c}{Raw logit lens} \\",
          r"\cmidrule(lr){4-8}\cmidrule(l){9-10}",
          trow(["Model", "Data", "Seed", r"\textsc{LoopTrace}", "Best", r"$\Delta_{\mathrm{best}}$", r"$p_{\mathrm{DiD}}$", "",
                r"$\Delta_{\mathrm{best}}$", ""])]  # fmt: skip
    bd = []
    for r in sorted(need(TL, "table", "rows"), key=lambda r: ("olmo2" in r["run"], "enron" in r["run"], r["epoch"], r["run"][-1])):
        t, w = r["tuned"], r["raw_same_weights"]
        m = "olmo2" if "olmo2" in r["run"] else "smollm2"
        dom = "Enron" if "enron" in r["run"] else "TOFU-Auth"
        bd.append(trow([mname(m), f"{dom} e{r['epoch']}", r["run"][-1], a3(t["looptrace"]), a3(t["best_auroc"]),
                        f"{d3(t['delta_best'])} {{\\tiny{fci(t['delta_best_ci'])}}}", fp(t["did_p"], "boot", False),
                        VSYM[t["verdict"]], d3(w["delta_best"]), VSYM[w["verdict"]]]))  # fmt: skip
    kl = []
    for mm, L in need(TL, "lens").items():
        ho = L["heldout"].values()
        kl.append(f"{mname('smollm2' if 'smollm2' in mm else 'olmo2')} {fnum(min(v['kl_raw'] for v in ho), 1)}--"
                  f"{fnum(max(v['kl_raw'] for v in ho), 1)} to {fnum(min(v['kl_tuned'] for v in ho), 2)}--"
                  f"{fnum(max(v['kl_tuned'] for v in ho), 2)}")
    tl_cap = (r"Non-looped controls read out with a tuned lens (an affine translator per probed layer, fitted on public "
              r"WikiText-103 text to the pre-fine-tuning model's final-layer distribution and shared by the pre-fine-tuning "
              r"and fine-tuned models) versus the raw logit lens on the same weights (4 readouts). Held-out KL to the final "
              r"layer drops from " + "; ".join(kl) + r" nats. Symbols as in Table~\ref{tab:app_rq1_full}.")
    envs.append(table_env(star=True, caption=tl_cap, label="tab:app_tunedlens", tabulars=[tabular("@{}lllcccccc c@{}", hd, bd)],
                          size=r"\scriptsize", colsep="4pt", place="tp"))  # fmt: skip
    write_tex(path, envs)


def tabA_rq2_matched(R2: dict, EE: dict, path: Path) -> None:
    """Appendix RQ2: membership distinguishability from the retrained model, TOST and utility for both guards (and the
    Ouro-2.6B loose-guard runs); early-exit generation from the utility-matched adapters."""
    envs = []
    sc = (("single_r1", r"$r{=}1$"), ("single_r2", r"$r{=}2$"), ("single_r4", r"$r{=}4$"), ("looptrace_full", r"\textsc{LoopTrace}"),
          ("bb_loss", "Loss"))  # fmt: skip
    hd = [r" & \multicolumn{5}{c}{MIA AUROC excess over the retrained model} & & \multicolumn{3}{c}{Utility} \\",
          r"\cmidrule(lr){2-6}\cmidrule(l){8-10}",
          trow(["Setting"] + [c for _, c in sc] + [r"TOST$_{0.1}$", r"$\Delta$NLL$_{\mathrm{ret}}$", "Ret.\\ RL", "Fgt.\\ RL"])]

    def row(lab: str, g: List[dict]) -> str:
        cells = []
        for score, _ in sc:
            d, k, n = p5_mia(g, score)
            cells.append(f"{d3(d)} ({k}/{n})" if d is not None else "--")
        t = [v["answer_delta_ret"]["tost_rR"]["0.1"]["equivalent"] for v in g]
        return trow([lab] + cells + [kn(sum(t), len(t)), d3(p5_util(g, "retain_eval_nll", rel=True)),
                                     a3(p5_util(g, "retain_eval_rougeL_recall")), a3(p5_util(g, "forget_heldout_rougeL_recall"))])

    bd = []
    for guard, gname in GUARDS:
        for split in ("forget05", "forget10"):
            bd.append(grow(10, f"Ouro-1.4B, {SPLIT_NAME[split]}, {gname}"))
            if guard == "loose":
                bd.append(row("No unlearning", p5_runs(R2, split, "ouro14", "last_lr3e-5", "target_before")))
            for meth in ("graddiff", "npo"):
                for ro in ("last", "uniform_all"):
                    g = p5_runs(R2, split, "ouro14", guard_tag(guard, meth, ro), meth)
                    if g:
                        bd.append(row(f"{METH_NAME[meth]} ({RO_SHORT[ro]})", g))
            if guard == "loose" and split == "forget05":
                for meth in PROJ_METHODS:
                    g = p5_runs(R2, split, "ouro14", "last_lr3e-5", meth)
                    if g:
                        bd.append(row(METH_NAME[meth] + " (seed 0)", g))
    bd.append(grow(10, f"Ouro-2.6B, {SPLIT_NAME['forget05']}, loose guard (seed 0)"))
    bd.append(row("No unlearning", p5_runs(R2, "forget05", "ouro26", "last_lr3e-5", "target_before")))
    for meth in ("graddiff", "npo"):
        for ro in ("last", "uniform_all"):
            g = p5_runs(R2, "forget05", "ouro26", f"{ro}_lr3e-5", meth)
            if g:
                bd.append(row(f"{METH_NAME[meth]} ({RO_SHORT[ro]})", g))
    envs.append(table_env(star=True, caption=(
        r"Unlearned versus retrained models on held-out TOFU QAs (seed means; seeds whose paired author-cluster 95\% CI "
        r"exceeds 0 in parentheses). MIA: AUROC of the supervised auditor separating forget from holdout authors at a "
        r"single step $r$, with \textsc{LoopTrace}, or with the zero-label loss at $r{=}R$, minus the same for the "
        r"retrained model on the same items. TOST$_{0.1}$: seeds whose 90\% CI of $\delta_{\mathrm{ret}}(R)$ lies within "
        r"$\pm0.10$ nats (equivalence to retraining). $\Delta$NLL$_{\mathrm{ret}}$: retain NLL minus that of the "
        r"retrained model; RL: ROUGE-L recall on retain / held-out forget QAs."),
        label="tab:app_rq2_matched", tabulars=[tabular("@{}lccccccccc@{}", hd, bd)], size=r"\scriptsize", colsep="2.6pt",
        place="tp"))  # fmt: skip
    # ---- early-exit generation
    modes = (("thr0.3", r"$\tau{=}0.3$"), ("r2", r"$r{=}2$"))
    hd = [r" & & \multicolumn{2}{c}{Forget, held-out QAs} & \multicolumn{2}{c}{Holdout authors} & \multicolumn{2}{c}{Forget, unlearned QAs} & \\",
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
          trow(["Split", "Checkpoint"] + [c for _, c in modes] * 3 + [r"Exit ($\tau{=}0.3$)"])]  # fmt: skip
    bd = []
    for split in ("forget05", "forget10"):
        for i, ck in enumerate(EE_CKPTS):
            cells = []
            for sub in ("forget_heldout", "holdout_heldout", "forget_fit"):
                for md, _ in modes:
                    pos, neg, n = ee_ci(EE, split, ck, md, sub)
                    v = d3(ee_d(EE, split, ck, md, sub))
                    cells.append(r"\textbf{" + v + "}" if pos == n and n else (r"\underline{" + v + "}" if neg == n and n else v))
            ex = EE["seed_mean"][split][ck]["thr0.3"]["forget_heldout"]["exit_mean"]["mean"]
            bd.append(trow([SPLIT_NAME[split] if i == 0 else "", EE_NAME[ck]] + cells + [fnum(ex, 2)]))
        bd.append(r"\midrule")
    bd.pop()
    envs.append(table_env(star=True, caption=(
        rf"Generation from unlearned Ouro-1.4B under early exit (utility-matched adapters; greedy, {EE['meta']['max_new']} "
        rf"new tokens, up to {EE['meta']['max_per_subset']} QAs per subset, 3 seeds). Entries: ROUGE-L recall under native "
        r"exit ($\tau{=}0.3$) or with the model truncated to two loop steps, minus the same checkpoint at full depth "
        r"(seed means); \textbf{bold} / \underline{underlined}: paired author-cluster 95\% CI above / below 0 in every seed. "
        r"Exit: mean exit step under $\tau{=}0.3$ ($R{=}4$)."),
        label="tab:app_eegen", tabulars=[tabular("@{}ll" + "c" * 7 + "@{}", hd, bd)], size=r"\scriptsize", colsep="3pt",
        place="tp"))  # fmt: skip
    write_tex(path, envs)


# ============================================================================================ outputs / check


def used_keys(paper: Path, main: str) -> set:
    files, _ = collect_inputs(paper, main)
    out = set()
    for f in files:
        if f.name != "numbers.tex":
            out.update(VAL_RX.findall(strip_comments(f.read_text())))
    return out


def write_numbers(N: Numbers, path: Path, keep: Optional[set] = None) -> None:
    lines = [header().rstrip(), NUMBERS_PREAMBLE.rstrip()]
    for k in sorted(N.d):
        if keep is not None and k not in keep:
            continue
        v = N.d[k]
        lines.append(f"\\setval{{{k}}}{{{v['value']}}} % {v['src']}")
    text = "\n".join(lines) + "\n"
    for rx in LEAKS:
        if rx.search(text):
            raise AssertionError(f"numbers.tex: anonymity leak /{rx.pattern}/")
    path.write_text(text)
    n = len(N.d) if keep is None else len(set(N.d) & keep)
    print(f"[numbers] {path} ({n} of {len(N.d)} keys{'; pruned to keys used by the paper' if keep is not None else ''})")


def write_key_index(N: Numbers, path: Path) -> None:
    lines = ["# `\\val{}` key index (auto-generated by scripts/make_acl_tables.py; do not edit)", "",
             f"{len(N.d)} keys. Rates carry `\\%`; `.diff`/`.dropub`/`.riseub` are percentage points; `.p`/`.pholm` are "
             "formatted p-values; `.robust`/`.n*` are counts.", "", "| key | value | source |", "|---|---|---|"]  # fmt: skip
    for k in sorted(N.d):
        v = N.d[k]
        lines.append(f"| `{k}` | `{v['value']}` | {v['src'].replace('|', '/')} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"[keys] {path}")


VAL_RX = re.compile(r"\\val\{([^{}#]+)\}")
SET_RX = re.compile(r"^\\setval\{([^{}]+)\}\{")
INPUT_RX = re.compile(r"\\(?:input|include)\{([^{}]+)\}")
GFX_RX = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}")


def strip_comments(t: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in t.splitlines())


def collect_inputs(paper: Path, main: str) -> Tuple[List[Path], List[str]]:
    seen, order, missing = set(), [], []

    def visit(rel: str) -> None:
        p = paper / (rel if rel.endswith(".tex") else rel + ".tex")
        if p in seen:
            return
        seen.add(p)
        if not p.exists():
            missing.append(str(p.relative_to(paper)))
            return
        order.append(p)
        for r in INPUT_RX.findall(strip_comments(p.read_text())):
            visit(r.strip())

    visit(main)
    return order, missing


def check(paper: Path, main: str, allow_unused: bool) -> int:
    nf = paper / "numbers.tex"
    if not nf.exists():
        print(f"[check] {nf} missing")
        return 1
    defined = {m.group(1) for ln in nf.read_text().splitlines() if (m := SET_RX.match(ln))}
    files, missing = collect_inputs(paper, main)
    used: Dict[str, List[str]] = defaultdict(list)
    rc = 0
    for f in files:
        if f.name == "numbers.tex":
            continue
        t = strip_comments(f.read_text())
        for k in VAL_RX.findall(t):
            used[k].append(str(f.relative_to(paper)))
        for g in GFX_RX.findall(t):
            gp = paper / g
            if not (gp.exists() or gp.with_suffix(".pdf").exists() or gp.with_suffix(".png").exists()):
                print(f"[check] missing figure {g} (in {f.relative_to(paper)})")
                rc = 1
        for rx in LEAKS:
            if rx.search(t):
                print(f"[check] anonymity leak /{rx.pattern}/ in {f.relative_to(paper)}")
                rc = 1
        if "tables" in f.parts:
            for rx, name in JARGON:
                if rx.search(t):
                    print(f"[check] protocol jargon '{name}' in {f.relative_to(paper)}")
                    rc = 1
    for m in missing:
        print(f"[check] missing \\input file: {m}")
        rc = 1
    undef = sorted(set(used) - defined)
    unused = sorted(defined - set(used))
    for k in undef:
        print(f"[check] UNDEFINED \\val{{{k}}} used in {sorted(set(used[k]))}")
    if undef:
        rc = 1
    if unused:
        by = Counter(k.rsplit(".", 1)[0] if k.count(".") > 1 else k for k in unused)
        print(f"[check] {len(unused)} UNUSED keys{' (allowed: --allow-unused)' if allow_unused else ''}; by prefix:")
        for pre, n in sorted(by.items()):
            print(f"         {pre}.*  ({n})")
        if not allow_unused:
            rc = 1
    print(f"[check] {len(files)} input files from {main}, {len(set(used))} keys used, {len(defined)} defined, "
          f"{len(undef)} undefined, {len(unused)} unused -> {'OK' if rc == 0 else 'FAIL'}")
    return rc


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--paper-dir", default=str(PROJECT_ROOT / "outputs" / "latex"))
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--main", default="acl_latex.tex", help="root .tex file whose \\input tree --check follows")
    p.add_argument("--check", action="store_true", help="only verify \\val keys / inputs / anonymity / jargon")
    p.add_argument("--allow-unused", action="store_true", help="--check: report but tolerate unused keys")
    p.add_argument("--prune", action="store_true",
                   help="write only the keys the paper's \\input tree uses into numbers.tex (val_keys.md / manifest keep all)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paper = Path(args.paper_dir)
    if args.check:
        sys.exit(check(paper, args.main, args.allow_unused))
    t0 = time.time()
    runs = Path(args.runs_dir) if args.runs_dir else default_runs()
    paths = {k: runs / v for k, v in SOURCES.items()}
    print(f"[p4] runs = {runs}")
    J = {k: load_json(p) for k, p in paths.items()}
    P4, P3 = J["P4"], J["P3"]

    # ---------------- MIA conditions (P3 seed 0 + P4)
    C3, C4 = load_conditions(P3, "P3"), load_conditions(P4, "P4")
    clash = set(C3) & set(C4)
    if clash:
        raise RuntimeError(f"condition keys in both P3 and P4: {sorted(clash)[:5]}")
    C = {**C3, **C4}
    CMAP.update(C)
    print(f"[p4] MIA conditions: P3 {len(C3)} + P4 {len(C4)} (P4 meta: {need(P4, 'meta', 'args', 'only')})")
    if len(C4) != 229:
        warn(f"P4 has {len(C4)} MIA conditions (expected: 229)")
    nz = attach_zlib(C, J["SUP"])
    na = attach_ablation(C, J["ABL"])
    print(f"[p4] Zlib attached to {nz} conditions, ablation rows to {na}")
    diffs = sorted([e["key"], e["verdict"]] for e in C.values() if (e["verdict"] == "robust") != bool(e["prereg"]))
    for k, v in diffs:
        print(f"[verdict] strict rule '{v}' vs pre-specified rule robust: {k}")

    N = Numbers()
    N.txt("proto.prereg.ndiff", str(len(diffs)), "conditions robust under the pre-registered rule (CI > 0, DiD p < .05) "
          "vs strict rule (+ DiD CI > 0); list in numbers_manifest.json")
    N.txt("proto.ncond", str(len(C)), "all audited MIA conditions (P3 seed 0 + P4)")
    M = rq1_main(C)
    attach_ref_rstar(M, J["P5"])
    emit_rq1_main(N, M)
    emit_tofu_epochs(N, C)
    ff = emit_ff(N, C)
    H = hdepth_cells(C)
    emit_hdepth(N, H, J["SUP"])
    CE, TM = emit_core(N, C, J["SUP"])
    emit_ablation(N, M, C)
    D = emit_defense(N, C, P3)
    rows, selfs = load_rq2([("RET14", J["RET14"]), ("RET26", J["RET26"])], runs)
    emit_rq2(N, rows, selfs, J["SUP"])
    HALT = {"ouro14": (J["H14"], J["H14J"]), "ouro26": (J["H26"], J["H26J"])}
    CONF = {"ouro14": (J["CONF14"], J["CONF14J"]), "ouro26": (J["CONF26"], J["CONF26J"])}
    rq3 = emit_rq3(N, HALT, J["HUGJ"], CONF)
    emit_data(N, M, P4)
    emit_p5_rq1(N, M, J["P5"], J["P5TL"])
    emit_p5_rq2(N, J["P5RQ2"], J["P5EE"], rows)
    emit_p5_rq3(N, J["P5J"], HALT)

    tdir = paper / "tables"
    tab1_rq1_main(M, tdir / "tab1_rq1_main.tex")
    # (the former main-body Table 2 is retired: its blocks live in tab:app_hdepth, tab:app_core and tab:app_defense)
    tab3_rq2_unlearning(J["P5RQ2"], tdir / "tab3_rq2_unlearning.tex")
    tab4_rq3_halting(HALT, J["P5J"], tdir / "tab4_rq3_halting.tex")
    tabA_models(C, M, tdir / "tabA_models.tex")
    tabA_rq1_full(C, tdir / "tabA_rq1_full_ci.tex")
    tabA_rq1_ablation(M, C, tdir / "tabA_rq1_ablation.tex")
    tabA_rq1_ff_hdepth(C, H, J["SUP"], TM, D, tdir / "tabA_rq1_ff_and_hdepth.tex")
    tabA_rq1_defense_full(D, tdir / "tabA_rq1_defense_full.tex")
    tabA_rq2_full(rows, selfs, J["SUP"], tdir / "tabA_rq2_full.tex")
    tabA_rq3_full(HALT, J["P5J"], tdir / "tabA_rq3_full.tex")
    tabA_rq1_audits(M, J["P5"], J["P5TL"], tdir / "tabA_rq1_audits.tex")
    tabA_rq2_matched(J["P5RQ2"], J["P5EE"], tdir / "tabA_rq2_matched.tex")

    keep = used_keys(paper, args.main) if args.prune else None
    write_numbers(N, paper / "numbers.tex", keep)
    rep = Path(args.reports_dir)
    write_key_index(N, rep / "val_keys.md")
    manifest = {"version": VERSION, "generated_s": round(time.time() - t0, 1),
                "sources": {k: {"path": f"runs/{v}", "sha1": sha1_of(paths[k])} for k, v in SOURCES.items()},
                "verdict_rule": "robust = CI(Delta_best) > 0 and DiD one-sided p < .05 and CI(DiD) > 0",
                "verdict_rule_differences_vs_preregistered": diffs, "ff_conditions": [e["key"] for e in ff],
                "huginn_holm": {f"{r}.{g}": v for (r, g), v in rq3.get("huginn", {}).items()},
                "warnings": WARNINGS, "keys": N.d}  # fmt: skip
    dump_json(manifest, rep / "numbers_manifest.json")
    # Fig 3 reads exactly the Table-11 (tab:app_defense) rows from here (single source of truth)
    pts = lambda es: [{"epoch": e["epoch"], "lt": e["lt"], "lt_ci": list(e["lt_ci"]), "non_nll": e["non_nll"],
                       "mem_nll": e["mem_nll"], "key": e["key"]} for e in sorted(es or [], key=lambda e: e["epoch"])]  # noqa: E731
    ek = D.get("exitkl.enron") or {}
    dump_json({"version": VERSION, "reference": pts(ek.get("ref")), "exitkl": pts(ek.get("cur")),
               "dp": {k: pts(v) for k, v in (D.get("dp") or {}).items()},
               "preft_non_nll": (D["dp"]["8"][0]["base_non_nll"] if (D.get("dp") or {}).get("8") else None)},
              rep / "fig3_defense_points.json")
    print(f"[manifest] {rep / 'numbers_manifest.json'}")
    print(f"[p4] done in {time.time() - t0:.0f}s; {len(N.d)} keys; {len(WARNINGS)} warnings")
    rc = check(paper, args.main, allow_unused=not args.prune)
    if rc:
        print("[p4] note: --check reported missing or unused keys against --main (optional when running without LaTeX source)")


if __name__ == "__main__":
    main()
