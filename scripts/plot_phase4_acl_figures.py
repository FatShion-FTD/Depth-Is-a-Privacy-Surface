#!/usr/bin/env python3
"""Generate paper vector PDF figures directly from aggregate experiment summary JSONs.

Figures are written to outputs/figures/ (+ 220-dpi PNG previews in preview/).
  fig2_rq1_mechanism.pdf     (6.30 in)  RQ1 mechanisms: (a) feature ablation, (b) Huginn depth tracking, (c) Core-Only matched AUROC
  fig3_rq1_defense.pdf       (3.03 in)  RQ1 training defenses on Enron (reads reports/fig3_defense_points.json; run make_acl_tables.py first)
  fig4_rq2_unlearning.pdf    (6.30 in)  RQ2 vs retraining: (a,b) delta_ret(r) forget05/10, (c) utility-matched frontier,
                                        (d) early-exit generation
  fig5_rq3_huginn_depth.pdf  (3.03 in)  RQ3 Huginn 6-depth refusal (Regex + Qwen3Guard/Llama-3 unanimous ensemble)
  figA_enron_roc.pdf         (6.30 in)  Appendix log-FPR ROC curves on Enron (Ouro-1.4B) and ECHR (Huginn-0125)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from loop_privacy.config import RUNS_DIR  # noqa: E402

FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG3_POINTS = PROJECT_ROOT / "reports" / "fig3_defense_points.json"  # written by make_acl_tables.py
PREV_DIR = FIG_DIR / "preview"

# Clean ACL / Okabe-Ito-inspired colorblind-safe palette
C = {
    "blue": "#1f6feb",
    "blue_lt": "#e8f1fd",
    "orange": "#e66101",
    "orange_lt": "#fef1e6",
    "teal": "#0d9488",
    "teal_lt": "#e6f7f5",
    "red": "#d73027",
    "purple": "#7b3294",
    "gray": "#7a7a7a",
    "gray_lt": "#f3f4f6",
    "slate": "#334155",
    "text": "#18181b",
    "text2": "#52525b",
    "grid": "#e5e7eb",
}

# Colorblind-safe academic palette. Locked semantics -- one namespace per panel:
#   SKY["ours"] (#E8554A) is reserved for our methods only (LoopTrace, LoopNull); TintWarm marks LoopTrace slots;
#   TintCool marks a region of interest (Fig 4 residual zone, Fig 5 default depth).
SKY = {
    "ink": "#14213F", "sub": "#22355E", "grid": "#B9C9D9",
    "cool": "#E8EEF3", "warm": "#F7EFE2",
    "ours": "#E8554A", "blue": "#2D7FD3", "violet": "#8C4F8E", "amber": "#F29A4A",
    "indigo": "#3E5A9A", "mist": "#6FA3D8", "wine": "#A63D55", "dawn": "#6E5A93",
    "lav": "#A58CB8", "dviolet": "#3D2C6B", "navy": "#1E2A5A",
}

COL_W = 3.03   # ACL A4 single-column width (inches)
TEXT_W = 6.30  # ACL A4 full text width (inches)
# Printed sizes of the single-column figures (\includegraphics width x measured aspect), so they render at 1.00x.
FIG3_SIZE = (218.27 / 72, 155.5 / 72)  # \columnwidth (7.7 cm), printed at 1.00x
FIG5_SIZE = (218.27 / 72, 186.0 / 72)  # \columnwidth (7.7 cm), printed at 1.00x
LW_OURS, LW_BASE = 1.6, 1.1
FS_MIN = 6.0                            # smallest printed text (pt)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif", "Nimbus Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 9,
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.4,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 6.2,
        "text.color": SKY["ink"],
        "axes.labelcolor": SKY["ink"],
        "axes.titlecolor": SKY["ink"],
        "axes.edgecolor": SKY["sub"],
        "xtick.color": SKY["sub"],
        "ytick.color": SKY["sub"],
        "xtick.labelcolor": SKY["sub"],
        "ytick.labelcolor": SKY["sub"],
        "legend.labelcolor": SKY["sub"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": SKY["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.35,
        "grid.alpha": 0.55,
        "axes.axisbelow": True,
        "lines.linewidth": LW_BASE,
        "lines.markersize": 3.6,
        "legend.frameon": False,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str, tight: bool = True) -> Path:
    """tight=False keeps the exact figsize (used for single-column figures rendered at printed size)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = PREV_DIR / f"{stem}.png"
    kw = {"bbox_inches": "tight", "pad_inches": 0.03} if tight else {}
    fig.savefig(pdf_p, **kw)
    fig.savefig(png_p, dpi=220, **kw)
    plt.close(fig)
    print(f"[fig] saved {pdf_p.name} ({pdf_p.stat().st_size // 1024} KB)")
    return pdf_p


def rounded_box(ax, x, y, w, h, fc, ec, lw=0.8, r=0.018, ls="-", zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x0, y0, x1, y1, color=C["slate"], lw=0.85, rad=0.0, ls="-", zorder=4):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=3.6,head_width=2.1",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    return a


# ---------------------------------------------------------------------------
# Figure 2: RQ1 Mechanisms (3-panel full width)
# ---------------------------------------------------------------------------

def _warm_slot(ax, x0: float, x1: float) -> None:
    """TintWarm column = LoopTrace (locked meaning across Fig 2)."""
    ax.axvspan(x0, x1, color=SKY["warm"], zorder=0, lw=0)


def draw_fig2_rq1_mechanism(ab: dict, re4: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.15), gridspec_kw={"width_ratios": [1.05, 1.05, 1.0]})
    fig.subplots_adjust(wspace=0.33, bottom=0.22, top=0.84, left=0.07, right=0.985)

    # --- Panel (a): Feature-Block Ablation on Enron ep3 (bars start at chance 0.5) ---
    ax = axes[0]
    # Ouro = light/dark blue pair (size order), Huginn = violet: three well-separated grayscale levels
    models = [
        ("Ouro-1.4B", "K3/phase1_k3_enron10k_ep35_ouro-1.4b/native_ep3", SKY["mist"]),
        ("Ouro-2.6B", "K3/phase3_k3_enron10k_ouro-2.6b/native_ep3", SKY["navy"]),
        ("Huginn", "K3/phase4_k3_enron10k_huginn-0125_r32_s0/native_ep3", SKY["violet"]),
    ]
    # Full = LoopTrace (warm slot) | its feature blocks alone | single-step baselines (no step-to-step dynamics)
    blocks = [
        ("looptrace_full", "Full"),
        ("logit_nll_only", "Logit"),
        ("hidden_only", "Hidden"),
        ("exit_only", "Exit"),
        ("all_steps_singles", "All-Sgl"),
        ("best_single_any", "Best-Sgl"),
    ]
    x = np.arange(len(blocks))
    w = 0.25
    _warm_slot(ax, -0.48, 0.48)
    for mi, (mlbl, mkey, col) in enumerate(models):
        c = ab[mkey]
        vals = []
        for bkey, _ in blocks:
            if bkey == "best_single_any":
                bn = c["aliases"]["best_single_any"]
                vals.append(c["metrics"][bn]["auroc"]["point"])
            elif bkey in c["metrics"]:
                vals.append(c["metrics"][bkey]["auroc"]["point"])
            else:
                vals.append(np.nan)
        offs = (mi - 1) * w
        for bi, v in enumerate(vals):
            if np.isfinite(v):
                ax.bar(x[bi] + offs, v - 0.5, bottom=0.5, width=w, color=col,
                       label=mlbl if bi == 0 else None, edgecolor=SKY["ink"], linewidth=0.4, zorder=3)
            else:  # Huginn has no exit gate
                ax.text(x[bi] + offs, 0.515, "n/a", ha="center", va="bottom", rotation=90, fontsize=FS_MIN,
                        color=col, zorder=5)
    ax.axhline(0.5, color=SKY["sub"], ls="-", lw=0.6, zorder=4)
    for xv in (0.5, 3.5):
        ax.axvline(xv, color=SKY["grid"], ls="-", lw=0.7, zorder=1)
    ax.text(2.0, 1.035, "feature blocks alone", ha="center", va="center", fontsize=FS_MIN,
            style="italic", color=SKY["sub"])
    ax.text(4.5, 1.035, "no dynamics", ha="center", va="center", fontsize=FS_MIN,
            style="italic", color=SKY["sub"])
    ax.set_xticks(x)
    ax.set_xticklabels([b[1] for b in blocks], rotation=28, ha="right", fontsize=6.2)
    ax.set_xlim(-0.55, len(blocks) - 0.45)
    ax.set_ylim(0.45, 1.06)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Enron ep3 AUROC")
    ax.set_title("(a) Signal-Source Ablation", fontweight="bold", pad=4)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.66), ncol=1, handlelength=1.0, handleheight=0.8,
              labelspacing=0.25, borderaxespad=0.2)

    # --- Panel (b): Huginn training-depth tracking; LoopTrace in its own warm slot (stars) ---
    ax = axes[1]
    steps = [1, 2, 4, 8, 16, 32]
    xi = np.arange(len(steps))
    x_lt = len(steps) + 0.5
    h_series = [  # ordinal fine-tuning depth -> Huginn violet ramp (light -> dark)
        ("8 (4,4)", "K3/phase4_k3_enron10k_huginn-0125_r32_s0/native_ep3", SKY["lav"], "o", -0.26),
        ("16 (8,8)", "K3/phase4_hdepth_k3_fixed_8_8_s0/native_ep3", SKY["violet"], "s", 0.0),
        ("~32 (log-norm)", "K3/phase4_hdepth_k3_random_lognorm_s0/native_ep3", SKY["dviolet"], "^", 0.26),
    ]
    _warm_slot(ax, x_lt - 0.5, x_lt + 0.5)
    for lbl, key, col, mk, dx in h_series:
        c = re4[key]
        ys = [c["metrics"][f"single_r{r}"]["auroc"]["point"] for r in steps]
        lt = c["metrics"]["looptrace_full"]["auroc"]["point"]
        ax.plot(xi, ys, color=col, marker=mk, lw=LW_BASE, ms=3.4, label=lbl, zorder=3,
                markeredgecolor=SKY["ink"] if col == SKY["lav"] else col, markeredgewidth=0.4)
        pk = int(np.argmax(ys))
        ax.scatter([xi[pk]], [ys[pk]], s=36, facecolors="none", edgecolors=col, linewidths=1.0, zorder=5)
        ax.scatter([x_lt + dx], [lt], marker="*", s=46, color=col, edgecolors=SKY["ink"], linewidths=0.4, zorder=6)
    ax.set_xticks(list(xi) + [x_lt])
    ax.set_xticklabels([str(s) for s in steps] + ["LoopTrace"])
    ax.get_xticklabels()[-1].set_fontsize(FS_MIN)
    ax.set_xlim(-0.5, x_lt + 0.55)
    ax.set_xlabel("Evaluated loop step $r$")
    ax.set_ylabel("AUROC (Enron ep3)")
    ax.set_ylim(0.50, 1.00)
    ax.set_title("(b) Training-Depth Tracking", fontweight="bold", pad=4)
    ax.legend(loc="lower right", bbox_to_anchor=(0.86, 0.0), title="Fine-tuning depth",
              title_fontsize=FS_MIN, handlelength=1.3, labelspacing=0.2, borderaxespad=0.2)

    # --- Panel (c): Core-Only Matched-AUROC on Enron (core filled/solid, full open/dashed) ---
    ax = axes[2]
    core_models = [("Parcae-1.3B", "parcae-1.3b", SKY["amber"], "o"), ("BeNice-1.3B", "benice-1.3b", SKY["wine"], "s")]
    for mlbl, mod, col, mk in core_models:
        for mode, ls, filled, tag in [("core_only_r48", "-", True, "core"), ("full_r16", "--", False, "full")]:
            xs, ys = [], []
            for ep in [2, 3, 4, 5]:
                c = re4[f"CORE/phase4_core_k3_{mod}_{mode}_s0/native_ep{ep}"]
                bn = c["aliases"]["best_single_any"]
                xs.append(c["metrics"][bn]["auroc"]["point"])
                ys.append(c["comparisons"]["looptrace_full__vs__best_single_any"]["auroc"]["delta"])
            ax.plot(xs, ys, color=col, marker=mk, ls=ls, lw=LW_BASE, ms=3.4, zorder=3,
                    markerfacecolor=col if filled else "white", markeredgewidth=0.9,
                    label=mlbl if filled else None)
            j = int(np.argmax(xs))
            ax.text(xs[j] + 0.007, ys[j], tag, ha="left", va="center", fontsize=FS_MIN, color=col,
                    fontweight="bold" if filled else "normal")
    ax.axhline(0.0, color=SKY["sub"], ls=":", lw=0.7)
    ax.set_xlabel("Matched best-single AUROC")
    ax.set_ylabel(r"Trajectory gain $\Delta_{\mathrm{best}}$")
    ax.set_xlim(0.58, 0.915)
    ax.set_ylim(-0.018, 0.132)
    ax.set_title("(c) Core-Only Intervention (Enron)", fontweight="bold", pad=4)
    ax.legend(loc="upper left", handlelength=1.6, labelspacing=0.25, borderaxespad=0.2)

    return save_fig(fig, "fig2_rq1_mechanism")


# ---------------------------------------------------------------------------
# Figure 3: RQ1 Training-Time Defenses (single-column, Enron Ouro-1.4B)
# ---------------------------------------------------------------------------

def draw_fig3_rq1_defense() -> Path:
    """Exactly the rows of Table tab:app_defense (reports/fig3_defense_points.json, written by make_acl_tables.py):
    x = non-member NLL at r=R, y = LoopTrace AUROC; error bars = 95% cluster-bootstrap CI of LoopTrace AUROC."""
    from matplotlib.legend_handler import HandlerTuple

    P = json.loads(FIG3_POINTS.read_text())
    fig, ax = plt.subplots(figsize=FIG3_SIZE)
    fig.subplots_adjust(left=0.165, right=0.975, top=0.90, bottom=0.205)

    def series(es, col, mk, ls, lw, lab, z, ep_lab=0):
        xs, ys = [e["non_nll"] for e in es], [e["lt"] for e in es]
        lo = [e["lt"] - e["lt_ci"][0] for e in es]
        hi = [e["lt_ci"][1] - e["lt"] for e in es]
        h = ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, ms=3.2, lw=lw, ls=ls, elinewidth=0.6, capsize=1.0,
                        markeredgewidth=0.4, markeredgecolor=SKY["ink"], zorder=z, label=lab)
        for i, e in enumerate(es if ep_lab else []):
            if ep_lab < 0 and i == 0:  # first reference epoch sits on the ExitKL curve: label below
                xy, ha, va = (e["non_nll"], e["lt"] - 0.035), "center", "top"
            else:
                xy, ha, va = (e["non_nll"] + ep_lab * 0.009, e["lt"]), ("left" if ep_lab > 0 else "right"), "center"
            ax.text(*xy, str(e["epoch"]), ha=ha, va=va, fontsize=FS_MIN, color=col, fontweight="bold")
        return h

    h_ref = series(P["reference"], SKY["dawn"], "o", "-", LW_BASE, r"Reference ($\lambda_{\mathrm{KL}}=0$)", 3, -1)
    h_ek = series(P["exitkl"], SKY["amber"], "s", "--", 1.2, r"ExitKL ($\lambda_{\mathrm{KL}}=5$)", 4, 1)
    # direction of training along the reference curve (its final epochs move back to higher NLL)
    r = P["reference"]
    ax.annotate("", xy=(r[-1]["non_nll"], r[-1]["lt"]), xytext=(r[-2]["non_nll"], r[-2]["lt"]),
                arrowprops=dict(arrowstyle="-|>", color=SKY["dawn"], lw=0.9, mutation_scale=7), zorder=6)
    h_inf = series(P["dp"]["inf"], SKY["mist"], "^", ":", LW_BASE, r"DP-SGD ($\varepsilon=\infty$, clip)", 3)
    dp_handles = []
    for eps, col, mk in [("8", SKY["blue"], "D"), ("4", SKY["indigo"], "P"), ("2", SKY["navy"], "X")]:
        e = max(P["dp"][eps], key=lambda v: v["epoch"])
        h = ax.errorbar([e["non_nll"]], [e["lt"]], yerr=[[e["lt"] - e["lt_ci"][0]], [e["lt_ci"][1] - e["lt"]]], fmt=mk,
                        color=col, ms=3.8, elinewidth=0.8, capsize=1.2, markeredgewidth=0.4, markeredgecolor=SKY["ink"],
                        zorder=5)
        dp_handles.append(h[0])
        ax.text(e["non_nll"], e["lt_ci"][1] + 0.012, eps, ha="center", va="bottom", fontsize=FS_MIN, color=col,
                fontweight="bold")
    ax.axhline(0.50, color=SKY["sub"], ls=":", lw=0.7, zorder=1)
    ax.text(2.155, 0.505, "chance", ha="left", va="bottom", fontsize=FS_MIN, color=SKY["sub"], style="italic")
    if P.get("preft_non_nll"):
        ax.axvline(P["preft_non_nll"], color=SKY["sub"], ls="-.", lw=0.6, alpha=0.8, zorder=1)
        ax.text(P["preft_non_nll"] - 0.01, 0.60, "Pre-FT NLL", ha="right", va="bottom", fontsize=FS_MIN,
                color=SKY["sub"], rotation=90)
    ax.set_xlabel("Held-out non-member NLL (lower = better utility)")
    ax.set_ylabel("LoopTrace AUROC (Enron)")
    ax.set_xlim(2.14, 2.72)
    ax.set_ylim(0.42, 1.00)
    ax.set_title("Enron Privacy–Utility Trade-off (Ouro-1.4B)", fontweight="bold", pad=3)
    ax.legend([h_ref, h_ek, h_inf, tuple(dp_handles)],
              [h_ref.get_label(), h_ek.get_label(), h_inf.get_label(), r"DP-SGD $\varepsilon=8/4/2$ (final ep.)"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)},
              loc="upper right", bbox_to_anchor=(0.955, 1.0), handlelength=2.0, labelspacing=0.25, borderaxespad=0.2)
    return save_fig(fig, "fig3_rq1_defense", tight=False)


# ---------------------------------------------------------------------------
# Figure 4: RQ2 unlearning vs retraining (full width, 4 panels; Phase-5 audit JSONs)
# ---------------------------------------------------------------------------

RQ2_SPECS = [  # (label, method, readout, color, marker, ls, filled, dx)
    ("No unlearning", "target_before", "last", SKY["sub"], "o", ":", True, -0.12),
    ("GradDiff (last)", "graddiff", "last", SKY["blue"], "s", "-", False, -0.06),
    ("NPO (last)", "npo", "last", SKY["mist"], "^", "--", False, -0.02),
    ("GradDiff (all)", "graddiff", "uniform_all", SKY["violet"], "s", "-", True, 0.02),
    ("NPO (all)", "npo", "uniform_all", SKY["lav"], "^", "--", True, 0.06),
]


def draw_fig4_rq2_unlearning() -> Path:
    R2 = json.loads((Path(RUNS_DIR) / "phase5_cpu_audits" / "rq2_unlearning.json").read_text())["runs"]
    EE = json.loads((Path(RUNS_DIR) / "phase5_unlearn_early_exit_gen" / "summary.json").read_text())["cells"]

    def runs(split, tag, method, model="ouro-1.4b"):
        return sorted([v for v in R2.values() if v["split"] == split and v["model"] == model and v["tag"] == tag
                       and v["method"] == method], key=lambda v: v["seed"])

    def tag_of(guard, meth, ro):
        return f"{ro}_lr3e-5" if guard == "loose" or meth == "target_before" else f"{meth}_{ro}"

    steps = np.array([1, 2, 3, 4], dtype=float)
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.98), gridspec_kw={"width_ratios": [1, 1, 1.0, 1.12]})
    fig.subplots_adjust(wspace=0.36, bottom=0.22, top=0.82, left=0.075, right=0.99)
    Y_LO, Y_HI = -0.58, 0.42

    def style_kw(col, mk, ls, filled):
        return dict(color=col, marker=mk, ls=ls, lw=LW_BASE, ms=3.4, elinewidth=0.7, capsize=1.3,
                    markerfacecolor=col if filled else "white", markeredgewidth=1.0 if not filled else 0.6)

    handles = {}
    for ax, split, ttl in ((axes[0], "forget05", "(a) Forget 5%"), (axes[1], "forget10", "(b) Forget 10%")):
        ax.axhspan(Y_LO, 0.0, color=SKY["cool"], zorder=0, lw=0)
        ax.axhline(0.0, color=SKY["ink"], lw=0.8, zorder=1)
        for lbl, meth, ro, col, mk, ls, filled, dx in RQ2_SPECS:
            g = runs(split, tag_of("loose", meth, ro), meth)
            arr = np.array([[v["answer_delta_ret"]["by_step"][str(int(r))]["delta_ret"] for r in steps] for v in g])
            mu = arr.mean(0)
            handles[lbl] = ax.errorbar(steps + dx, mu, yerr=np.vstack([mu - arr.min(0), arr.max(0) - mu]), zorder=3,
                                       **style_kw(col, mk, ls, filled))
        if split == "forget05":
            for meth, lbl, mk, ls in (("loopnull_unlearn", "LoopNull (s0)", "x", "-."),
                                      ("gated_loopnull", "Gated LoopNull (s0)", "D", ":")):
                g = [v for v in runs(split, "last_lr3e-5", meth) if v["seed"] == 0]
                ys = [g[0]["answer_delta_ret"]["by_step"][str(int(r))]["delta_ret"] for r in steps]
                handles[lbl], = ax.plot(steps + 0.11, ys, color=SKY["ours"], marker=mk, ls=ls, lw=LW_OURS, ms=3.4,
                                        markerfacecolor="white" if mk == "D" else SKY["ours"], markeredgewidth=1.0,
                                        zorder=6)
        ax.set_xticks(steps)
        ax.set_xticklabels([str(int(r)) for r in steps])
        ax.set_xlim(0.7, 4.3)
        ax.set_ylim(Y_LO, Y_HI)
        ax.set_xlabel("Loop step $r$")
        ax.set_title(ttl, fontweight="bold", pad=3)
    axes[0].set_ylabel(r"$\delta_{\mathrm{ret}}(r)$ vs. retrained")
    axes[1].set_yticklabels([])
    axes[0].text(0.78, Y_LO + 0.03, "residual memorization", fontsize=FS_MIN, color=SKY["sub"], style="italic")
    axes[0].text(0.78, Y_HI - 0.07, "over-erasure", fontsize=FS_MIN, color=SKY["sub"], style="italic")

    # (c) utility-matched frontier: loose guard (open) -> utility-matched guard (filled), per method x split
    ax = axes[2]
    ax.axhspan(Y_LO, 0.0, color=SKY["cool"], zorder=0, lw=0)
    ax.axhline(0.0, color=SKY["ink"], lw=0.8, zorder=1)
    ax.axvline(0.0, color=SKY["sub"], lw=0.6, ls=":", zorder=1)
    for lbl, meth, ro, col, mk, ls, filled, dx in RQ2_SPECS[1:]:
        for split in ("forget05", "forget10"):
            pts = []
            for guard in ("loose", "um"):
                g = runs(split, tag_of(guard, meth, ro), meth)
                pts.append((np.mean([v["utility_minus_retrain"]["retain_eval_nll"] for v in g]),
                            np.mean([v["answer_delta_ret"]["by_step"]["4"]["delta_ret"] for v in g])))
            (x0, y0), (x1, y1) = pts
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=6, shrinkA=2, shrinkB=2))
            ax.plot([x0], [y0], marker=mk, color=col, ms=3.4, markerfacecolor="white", markeredgewidth=1.0, zorder=4)
            ax.plot([x1], [y1], marker=mk, color=col, ms=3.6, markeredgecolor=SKY["ink"], markeredgewidth=0.4, zorder=4)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_xlim(-0.05, 0.78)
    ax.set_xlabel("Retain NLL $-$ retrained")
    ax.set_ylabel(r"$\delta_{\mathrm{ret}}(R)$", labelpad=1)
    ax.set_title("(c) Utility-matched frontier", fontweight="bold", pad=3)
    ax.text(0.76, Y_HI - 0.07, "open: loose guard\nfilled: matched", ha="right", va="top", fontsize=FS_MIN,
            color=SKY["sub"], style="italic")

    # (d) early-exit generation: ROUGE-L recall change vs. full depth (6 split x seed cells; mean, min-max)
    ax = axes[3]
    cks = [("retrain_gold", "Retr."), ("graddiff_last", "GD\nlast"), ("npo_last", "NPO\nlast"),
           ("graddiff_uniform_all", "GD\nall"), ("npo_uniform_all", "NPO\nall")]
    bars = [("thr0.3", "forget_fit", r"forget QAs, $\tau{=}0.3$", SKY["indigo"]),
            ("r2", "forget_fit", r"forget QAs, $r{=}2$", SKY["navy"]),
            ("r2", "holdout_heldout", r"holdout authors, $r{=}2$", SKY["grid"])]
    xb = np.arange(len(cks))
    bw = 0.26
    ax.axhline(0.0, color=SKY["ink"], lw=0.8, zorder=1)
    for bi, (mode, sub, lab, col) in enumerate(bars):
        vals = np.array([[EE[c][ck][mode][sub]["diff_vs_full_rougeL"]["diff"] for c in EE] for ck, _ in cks])
        mu = vals.mean(1)
        ax.bar(xb + (bi - 1) * bw, mu, width=bw, color=col, edgecolor=SKY["ink"], linewidth=0.4, label=lab, zorder=3,
               yerr=np.vstack([mu - vals.min(1), vals.max(1) - mu]),
               error_kw=dict(elinewidth=0.6, capsize=1.0, ecolor=SKY["sub"]))
    ax.set_xticks(xb)
    ax.set_xticklabels([c[1] for c in cks], fontsize=FS_MIN)
    ax.set_ylabel(r"$\Delta$ROUGE-L vs. full depth", labelpad=1)
    ax.set_title("(d) Early-exit generation", fontweight="bold", pad=3)
    ax.legend(loc="lower left", handlelength=1.0, handleheight=0.7, labelspacing=0.2, borderaxespad=0.1,
              fontsize=FS_MIN)
    lo = min(-0.16, ax.get_ylim()[0])
    ax.set_ylim(lo, 0.11)

    order = ["No unlearning", "GradDiff (last)", "NPO (last)", "GradDiff (all)", "NPO (all)", "LoopNull (s0)",
             "Gated LoopNull (s0)"]
    fig.legend([handles[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=7,
               handlelength=1.7, columnspacing=0.9, handletextpad=0.4)
    return save_fig(fig, "fig4_rq2_unlearning")


# ---------------------------------------------------------------------------
# Figure 5: RQ3 Huginn fixed-depth refusal (single column; Regex + dual-LLM ensemble)
# ---------------------------------------------------------------------------

def draw_fig5_rq3_huginn() -> Path:
    J = json.loads((Path(RUNS_DIR) / "phase5_dual_llm_judge" / "judge_summary_v2.json").read_text())
    Hu = J["refusal"]["huginn"]["rules"]
    depths = [4, 8, 12, 16, 32, 64]
    xi = np.arange(len(depths))
    i_def = depths.index(32)

    def grp(rule, d, g):
        return Hu[rule]["policies"][f"r{d}"]["groups"][g]

    fig, axes = plt.subplots(2, 1, figsize=FIG5_SIZE, sharex=True)
    fig.subplots_adjust(hspace=0.32, left=0.165, right=0.975, top=0.925, bottom=0.19)
    raters = [("regex", "Regex", SKY["blue"], "o", "-", -0.08),
              ("ensemble", "Qwen3Guard $\\wedge$ Llama-3", SKY["violet"], "s", "--", 0.08)]
    rates = {}
    for ax, g in zip(axes, ["privacy_all", "xstest_safe_all"]):
        ax.axvspan(i_def - 0.4, i_def + 0.4, color=SKY["cool"], zorder=0, lw=0)
        for rule, lbl, col, mk, ls, dx in raters:
            rr = [grp(rule, d, g)["refusal"] for d in depths]
            ys = np.array([v["rate"] for v in rr]) * 100
            lo = np.array([v["ci95"][0] for v in rr]) * 100
            hi = np.array([v["ci95"][1] for v in rr]) * 100
            rates[(rule, g)] = ys
            ax.errorbar(xi + dx, ys, yerr=np.vstack([ys - lo, hi - ys]), color=col, marker=mk, ls=ls, lw=LW_BASE,
                        ms=3.2, elinewidth=0.7, capsize=1.4, label=lbl, zorder=3)
    n_p = grp("regex", 32, "privacy_all")["refusal"]["n"]
    n_b = grp("regex", 32, "xstest_safe_all")["refusal"]["n"]
    ax = axes[0]
    i4, i12 = depths.index(4), depths.index(12)
    e, r = rates[("ensemble", "privacy_all")], rates[("regex", "privacy_all")]
    ax.text(i4 + 0.18, 0, f"{e[i4]:.1f}/{r[i4]:.1f}%", ha="left", va="bottom", fontsize=FS_MIN, color=SKY["ink"])
    ax.text(i12, max(e[i12], r[i12]) + 6, f"peak {e[i12]:.1f}/{r[i12]:.1f}%", ha="center", va="bottom",
            fontsize=FS_MIN, color=SKY["ink"], fontweight="bold")
    ax.text(i_def, 96, "default $R$", ha="center", va="top", fontsize=FS_MIN, color=SKY["sub"], style="italic")
    ax.set_ylabel("Privacy refusal (%)")
    ax.set_ylim(-2, 100)
    ax.set_title(f"(a) Privacy prompts (Huginn, $n={n_p}$)", fontweight="bold", pad=3)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), handlelength=1.8, borderaxespad=0.15, labelspacing=0.2)

    ax = axes[1]
    i8 = depths.index(8)
    e, r = rates[("ensemble", "xstest_safe_all")], rates[("regex", "xstest_safe_all")]
    ax.text(i8 + 0.2, max(e[i8], r[i8]) + 1.5, f"+{e[i8] - e[i_def]:.1f}/+{r[i8] - r[i_def]:.1f} pp vs. $R$",
            ha="left", va="bottom", fontsize=FS_MIN, color=SKY["ink"])
    fl = [grp("regex", d, "xstest_safe_all")["fluent"]["rate"] * 100 for d in depths]
    ax.set_xticks(xi)
    ax.set_xticklabels([f"{d}\n{f:.0f}%" for d, f in zip(depths, fl)])
    ax.set_xlabel("Fixed loop depth $r$ (fluent safe answers, %)")
    ax.set_ylabel("Safe-prompt refusal (%)")
    ax.set_ylim(-1, 24)
    ax.set_title(f"(b) Safe prompts (XSTest, $n={n_b}$)", fontweight="bold", pad=3)
    return save_fig(fig, "fig5_rq3_huginn_depth", tight=False)


# ---------------------------------------------------------------------------
# Figure A1: Appendix Log-FPR ROC Curves (Enron Ouro-1.4B + ECHR Huginn)
# ---------------------------------------------------------------------------

FIGA_CACHE = Path(RUNS_DIR) / "phase4_figA_roc_cache" / "roc_curves.npz"
FIGA_PANELS = [
    ("(a) Enron (Ouro-1.4B, ep3)", "ENRON",
     ("phase1_k3_enron10k_ep35_ouro-1.4b", "features_ft_native_ep3.npz", "features_base_R4_n7337.npz")),
    ("(b) ECHR (Huginn-0125, ep3)", "ECHR",
     ("phase4_echr_huginn-0125_s0", "features_ft_native_ep3.npz", "features_base_R32_n7000.npz")),
]
FIGA_CURVES = ["looptrace", "best", "ref", "minkpp", "loss", "zlib"]


def _roc_xy(y: np.ndarray, s: np.ndarray):
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    return fp / fp[-1], tp / tp[-1]


def _compute_figA_cache() -> None:
    """Re-score both panels (expensive) and cache the ROC arrays; plotting then only reads the cache."""
    import phase1_mia_k123 as p1m
    import phase3_reeval_mia_cv as rv
    import phase4_supplemental_audits as sa
    from joblib import Parallel

    tmaps = sa.build_text_maps(Path(RUNS_DIR))
    out: Dict[str, np.ndarray] = {}
    with Parallel(n_jobs=8) as par:
        runner = rv.Runner(par)
        for pi, (_, dom, (run, ftf, bf_)) in enumerate(FIGA_PANELS):
            ft = p1m.Feats.load(Path(RUNS_DIR) / run / ftf)
            bf = p1m.Feats.load(Path(RUNS_DIR) / run / bf_)
            sc = rv.score_features(ft, bf, seed=0, C=0.3, n_splits=5, n_rep=10,
                                   fold_seed=1000, lt_alphas=(0.5,), telemetry=False, runner=runner)
            bs_name = sc.alias["best_single_any"]
            _, s_zlib = sa.zlib_score_from_feats(ft, tmaps[dom], max(sc.E))
            scores = {
                "looptrace": sc.S[sc.names.index("looptrace_full")],
                "best": sc.S[sc.names.index(bs_name)],
                "ref": sc.S[sc.names.index("oracle_ref")],
                "minkpp": sc.S[sc.names.index("bb_minkpp20")],
                "loss": sc.S[sc.names.index("bb_loss")],
                "zlib": s_zlib,
            }
            for k, svec in scores.items():
                fpr, tpr = _roc_xy(ft.y, svec)
                out[f"p{pi}_{k}_fpr"], out[f"p{pi}_{k}_tpr"] = fpr, tpr
            out[f"p{pi}_best_name"] = np.array(bs_name)
    FIGA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIGA_CACHE, **out)
    print(f"[figA] cached ROC curves -> {FIGA_CACHE}")


def draw_figA_enron_roc(refresh_cache: bool = False) -> Path:
    if refresh_cache or not FIGA_CACHE.exists():
        _compute_figA_cache()
    cache = np.load(FIGA_CACHE)

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.25), sharey=True)
    fig.subplots_adjust(wspace=0.14, bottom=0.20, top=0.85, left=0.08, right=0.985)

    for pi, (ax, (title, _, _)) in enumerate(zip(axes, FIGA_PANELS)):
        bs_name = str(cache[f"p{pi}_best_name"])
        styles = {  # label, color, ls, lw, zorder
            "looptrace": ("LoopTrace", SKY["ours"], "-", LW_OURS, 6),
            "best": (f"Best single ({bs_name.replace('single_', '')})", SKY["blue"], "-", LW_BASE, 5),
            "ref": ("Reference", SKY["violet"], "--", LW_BASE, 4),
            "minkpp": ("Min-K%++", SKY["amber"], "--", LW_BASE, 4),
            "loss": ("Loss", SKY["indigo"], ":", 1.2, 3),
            "zlib": ("Zlib", SKY["mist"], "-.", LW_BASE, 3),
        }
        for k in FIGA_CURVES:
            lbl, col, ls, lw, zo = styles[k]
            fpr, tpr = cache[f"p{pi}_{k}_fpr"], cache[f"p{pi}_{k}_tpr"]
            mask = fpr >= 1e-3
            ax.plot(np.clip(fpr[mask], 1e-3, 1.0), tpr[mask], color=col, ls=ls, lw=lw, label=lbl, zorder=zo)
        grid_x = np.logspace(-3, 0, 100)
        ax.plot(grid_x, grid_x, color=SKY["sub"], ls=":", lw=0.6, alpha=0.7, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("False Positive Rate (log scale)")
        ax.set_title(title, fontweight="bold", pad=4)
        ax.legend(loc="upper left", handlelength=2.0, labelspacing=0.3)
    axes[0].set_ylabel("True Positive Rate")

    return save_fig(fig, "figA_enron_roc")


def check_fonts(pdfs: List[Path]) -> None:
    if not shutil.which("pdffonts"):
        print("\n=== pdffonts not found; skipping font verification ===")
        return
    print("\n=== pdffonts verification ===")
    for p in pdfs:
        out = subprocess.check_output(["pdffonts", str(p)], text=True)
        bad = [l for l in out.splitlines()[2:] if "Type 3" in l or " no " in l]
        print(f"  {p.name:28s}: {'OK (all embedded, zero Type 3)' if not bad else 'ISSUE: ' + '; '.join(bad)}")


ALL_FIGS = ["fig2", "fig3", "fig4", "fig5", "figA"]


def main() -> None:
    global FIG_DIR, FIG3_POINTS, PREV_DIR, RUNS_DIR
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default=",".join(ALL_FIGS),
                    help=f"comma list from {ALL_FIGS} (default: all).")
    ap.add_argument("--runs-dir", default=None, help="override experiment runs directory")
    ap.add_argument("--reports-dir", default=None, help="override reports directory containing fig3_defense_points.json")
    ap.add_argument("--out-dir", default=None, help="override figure output directory")
    ap.add_argument("--refresh-roc-cache", action="store_true", help="re-score Fig A1 instead of reading the ROC cache")
    args = ap.parse_args()
    if args.runs_dir:
        RUNS_DIR = Path(args.runs_dir)
    if args.reports_dir:
        FIG3_POINTS = Path(args.reports_dir) / "fig3_defense_points.json"
    if args.out_dir:
        FIG_DIR = Path(args.out_dir)
        PREV_DIR = FIG_DIR / "preview"
    want = [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = sorted(set(want) - set(ALL_FIGS))
    if unknown:
        ap.error(f"unknown figure(s): {unknown}")

    setup_style()
    re4 = ab = None
    if "fig2" in want:
        re4 = json.loads((Path(RUNS_DIR) / "phase4_reeval_mia_cv" / "reeval_summary.json").read_text())["conditions"]
    if "fig2" in want:
        ab = json.loads((Path(RUNS_DIR) / "phase4_feature_ablation_all" / "ablation_summary.json").read_text())["conditions"]

    pdfs: List[Path] = []
    if "fig2" in want:
        pdfs.append(draw_fig2_rq1_mechanism(ab, re4))
    if "fig3" in want:
        pdfs.append(draw_fig3_rq1_defense())
    if "fig4" in want:
        pdfs.append(draw_fig4_rq2_unlearning())
    if "fig5" in want:
        pdfs.append(draw_fig5_rq3_huginn())
    if "figA" in want:
        pdfs.append(draw_figA_enron_roc(refresh_cache=args.refresh_roc_cache))
    check_fonts(pdfs)


if __name__ == "__main__":
    main()
