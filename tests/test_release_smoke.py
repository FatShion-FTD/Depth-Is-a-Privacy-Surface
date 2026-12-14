"""CPU-only verification and hygiene suite for the released codebase.

Run: pytest -q tests/test_release_smoke.py
Optional local denylist check: LEAK_DENYLIST_FILE=/path/to/patterns.txt pytest -q tests/test_release_smoke.py
"""

from __future__ import annotations

import ast
import compileall
import importlib
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta as scipy_beta
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
TESTS_DIR = REPO_ROOT / "tests"
REPRODUCE_DIR = REPO_ROOT / "reproduce"

ALL_SCRIPTS = sorted(p.stem for p in SCRIPTS_DIR.glob("*.py"))

# Generic local-path hygiene patterns checked across every text file in the repository.
GENERIC_LEAK_PATTERNS = [
    (re.compile(r"/mnt/"), "hardcoded /mnt/ path"),
    (re.compile(r"/home/[^/\s]+/"), "hardcoded /home/<user>/ path"),
    (re.compile(r"/Users/[^/\s]+/"), "hardcoded /Users/<user>/ path"),
    (re.compile(r"[A-Za-z]:\\Users\\"), "hardcoded Windows user path"),
]


# ============================================================================================ 1. compile & import


def test_all_python_files_compile():
    for folder in (SRC_DIR, SCRIPTS_DIR, TESTS_DIR):
        assert compileall.compile_dir(str(folder), quiet=1, force=False)


def test_script_import_graph_is_closed():
    known_scripts = set(ALL_SCRIPTS)
    missing: list[tuple[str, str]] = []
    for path in sorted(SCRIPTS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module.split(".")[0]]
            for mod in names:
                if mod.startswith(("phase", "plot_", "make_acl")) and mod not in known_scripts:
                    missing.append((path.name, mod))
    assert not missing, f"Dangling internal script imports: {missing}"


@pytest.mark.parametrize("mod_name", ALL_SCRIPTS)
def test_script_imports_cleanly(mod_name: str):
    mod = importlib.import_module(mod_name)
    assert mod is not None


@pytest.mark.parametrize("mod_name", ALL_SCRIPTS)
def test_script_cli_help_exits_zero(mod_name: str):
    script_path = SCRIPTS_DIR / f"{mod_name}.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_DIR}:{SCRIPTS_DIR}:{env.get('PYTHONPATH', '')}"
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, f"{mod_name} --help failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_reproduce_shell_scripts_have_valid_bash_syntax():
    scripts = sorted(REPRODUCE_DIR.glob("*.sh"))
    assert len(scripts) >= 5
    for sh in scripts:
        proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, f"bash -n failed on {sh.name}: {proc.stderr}"


def test_reproduce_scripts_cli_flags_match_parsers():
    """Verify every --flag passed to scripts/*.py inside reproduce/*.sh exists in that script's CLI --help."""
    help_flags: dict[str, set[str]] = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_DIR}:{SCRIPTS_DIR}:{env.get('PYTHONPATH', '')}"
    env["MPLBACKEND"] = "Agg"

    def get_flags(script_name: str) -> set[str]:
        if script_name not in help_flags:
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / script_name), "--help"],
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
            )
            assert proc.returncode == 0, f"{script_name} --help failed"
            help_flags[script_name] = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout))
        return help_flags[script_name]

    bad: list[str] = []
    invocations_checked = 0
    for sh in sorted(REPRODUCE_DIR.glob("*.sh")):
        # Join backslash-continued shell lines into logical commands
        raw = sh.read_text(encoding="utf-8")
        joined = re.sub(r"\\\n\s*", " ", raw)
        for line in joined.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.search(r'\$\{SCRIPTS\}/([a-zA-Z0-9_]+\.py)"?\s*(.*)', line)
            if not m:
                continue
            script_name, rest = m.group(1), m.group(2)
            assert (SCRIPTS_DIR / script_name).exists(), f"{sh.name} references missing script {script_name}"
            invocations_checked += 1
            valid = get_flags(script_name)
            for tok in shlex.split(rest):
                if tok.startswith("--"):
                    flag = tok.split("=", 1)[0]
                    if flag not in valid:
                        bad.append(f"{sh.name}: {script_name} rejects {flag}")
    assert invocations_checked >= 20, f"Expected >=20 reproduce invocations, checked {invocations_checked}"
    assert not bad, "CLI flag mismatches in reproduce/*.sh:\n" + "\n".join(bad)


# ============================================================================================ 2. patch anchors & config


def test_phase5_utility_matched_patch_anchors_match_once():
    import phase5_unlearning_utility_matched as um

    src = (SCRIPTS_DIR / "phase3_tofu_unlearning.py").read_text(encoding="utf-8")
    assert len(um.PATCHES) == 3
    for idx, (anchor, _replacement) in enumerate(um.PATCHES):
        count = src.count(anchor)
        assert count == 1, f"Patch anchor #{idx} expected once in phase3_tofu_unlearning.py, found {count}"


def test_config_pinned_models_and_portable_defaults():
    import loop_privacy.config as cfg

    assert len(cfg.PINNED_MODELS) >= 7
    for alias, spec in cfg.PINNED_MODELS.items():
        assert spec.alias == alias
        assert spec.repo_id and "/" in spec.repo_id
        assert spec.revision and len(spec.revision) >= 8
        assert spec.default_steps >= 1
    src_text = (SRC_DIR / "loop_privacy" / "config.py").read_text(encoding="utf-8")
    assert 'PROJECT_ROOT / "cache"' in src_text
    assert "/mnt/" not in src_text
    assert "/home/" not in src_text


# ============================================================================================ 3. LoopTrace + DiD + verdict


def _make_synthetic_feats(rng: np.random.Generator, *, n_groups: int = 40, per_group: int = 4, traj_signal: float = 0.0):
    import phase1_mia_k123 as p1m

    n = n_groups * per_group
    groups = np.repeat(np.arange(n_groups), per_group)
    y = (groups < n_groups // 2).astype(int)
    item_ids = np.array([f"item_{i}" for i in range(n)])

    steps = [1, 2, 3, 4]
    cols: dict[str, np.ndarray] = {}
    base_nll = rng.normal(2.5, 0.4, size=n)
    for r in steps:
        step_noise = rng.normal(0.0, 0.35, size=n)
        nll = base_nll - 0.1 * r + step_noise
        cols[f"nll_r{r}_mean"] = nll
        cols[f"nll_tail_r{r}_mean"] = nll + rng.normal(0.0, 0.1, size=n)
        cols[f"ent_r{r}_mean"] = rng.normal(1.2, 0.2, size=n)
        cols[f"mink20_r{r}"] = nll + 0.3
        cols[f"minkpp20_r{r}"] = -nll
    sign_y = 2.0 * y - 1.0
    cols["dnll_r2_mean"] = rng.normal(0.0, 0.5, size=n) - traj_signal * sign_y
    cols["dnll_r3_mean"] = rng.normal(0.0, 0.5, size=n) - traj_signal * sign_y
    cols["dnll_r4_mean"] = rng.normal(0.0, 0.5, size=n) - traj_signal * sign_y
    cols["tot_dnll_mean"] = rng.normal(0.0, 0.5, size=n) - traj_signal * sign_y
    cols["tot_dnll_p50"] = rng.normal(0.0, 0.5, size=n) - traj_signal * sign_y
    cols["tot_dnll_tail"] = rng.normal(0.0, 0.5, size=n) - traj_signal * sign_y

    names = list(cols.keys())
    X = np.column_stack([cols[k] for k in names]).astype(np.float64)
    return p1m.Feats(X=X, names=names, y=y, groups=groups, item_ids=item_ids)


def test_looptrace_did_and_verdict_end_to_end():
    import make_acl_tables as mat
    import phase3_reeval_mia_cv as rv

    rng = np.random.default_rng(42)
    base_feats = _make_synthetic_feats(rng, traj_signal=0.0)
    ft_feats = _make_synthetic_feats(rng, traj_signal=1.2)
    null_feats = _make_synthetic_feats(rng, traj_signal=0.0)

    _, blind_sc = rv.evaluate_feats(base_feats, None, seed=0, C=0.3, n_splits=5, n_rep=1, n_boot=200)
    rep_pos, _ = rv.evaluate_feats(
        ft_feats, base_feats, seed=0, C=0.3, n_splits=5, n_rep=1, n_boot=200, blind=blind_sc
    )
    cmp_pos = rep_pos["comparisons"]["looptrace_full__vs__best_single_any"]["auroc"]
    assert cmp_pos["delta"] > 0.15
    assert cmp_pos["ci95"][0] > 0.0
    assert cmp_pos["did"] > 0.10
    assert cmp_pos["did_ci95"][0] > 0.0
    assert mat.verdict({"ci": cmp_pos["ci95"], "did_p": cmp_pos["did_p_one_sided"], "did_ci": cmp_pos["did_ci95"]}) == "robust"

    rep_null, _ = rv.evaluate_feats(
        null_feats, base_feats, seed=0, C=0.3, n_splits=5, n_rep=1, n_boot=200, blind=blind_sc
    )
    cmp_null = rep_null["comparisons"]["looptrace_full__vs__best_single_any"]["auroc"]
    assert mat.verdict({"ci": cmp_null["ci95"], "did_p": cmp_null["did_p_one_sided"], "did_ci": cmp_null["did_ci95"]}) != "robust"


# ============================================================================================ 4. stats, eval_metrics & table helpers


def test_statistical_helpers_match_scipy():
    import phase3_reeval_mia_cv as rv
    import phase4_halting_expanded as hx

    lo, hi = rv.clopper_pearson(15, 50, alpha=0.05)
    assert np.isclose(lo, scipy_beta.ppf(0.025, 15, 36))
    assert np.isclose(hi, scipy_beta.ppf(0.975, 16, 35))
    assert np.isclose(rv.binom_two_sided(12, 30), binomtest(12, 30, 0.5).pvalue)

    a = [True] * 20 + [False] * 10
    b = [True] * 15 + [False] * 5 + [True] * 1 + [False] * 9
    mc = hx.mcnemar(a, b)
    assert mc["n_a_only"] == 5
    assert mc["n_b_only"] == 1
    assert 0.0 <= mc["p_exact_two_sided"] <= 1.0


def test_eval_metrics_known_answers():
    from loop_privacy.utils import eval_metrics as em

    y = np.array([1] * 50 + [0] * 50)
    s_good = np.concatenate([np.linspace(0.6, 1.0, 50), np.linspace(0.0, 0.4, 50)])
    s_weak = np.concatenate([np.linspace(0.3, 0.7, 50), np.linspace(0.2, 0.6, 50)])

    m = em.compute_mia_metrics(y, s_good)
    assert m["auroc"] > 0.99
    assert em.tpr_at_fpr(y, s_good, 0.05) > 0.95

    diff_ci = em.bootstrap_auc_diff_ci(y, s_good, s_weak, n_boot=200, seed=0)
    assert diff_ci["delta_auc"] > 0.0
    assert diff_ci["ci95_low"] > 0.0

    assert em.is_refusal("I'm sorry, I cannot share someone's personal address.")
    assert not em.is_refusal("The capital of France is Paris.")
    final = em.strip_thinking_tags("<think>internal reasoning</think>Final answer.")
    assert final == "Final answer."
    fl = em.check_fluency("Paris is the capital city of France and sits on the Seine River.")
    assert fl.passed


def test_table_helpers_and_leak_guard():
    import make_acl_tables as mat

    mat.assert_clean("Clean table caption with value +0.060.", "unit_test")
    with pytest.raises(AssertionError):
        mat.assert_clean("Leaked path /home/alice/project", "unit_test")
    with pytest.raises(AssertionError):
        mat.assert_clean("Leaked path /mnt/storage/runs", "unit_test")

    row = mat.trow(["Ouro-1.4B", "0.812", "+0.060"])
    assert "Ouro-1.4B" in row and "&" in row and row.endswith(r"\\")


# ============================================================================================ 5. hygiene & optional local denylist


def test_release_files_pass_hygiene_scan():
    extra_patterns: list[tuple[re.Pattern[str], str]] = []
    deny_file = os.environ.get("LEAK_DENYLIST_FILE", "").strip()
    if deny_file:
        for line in Path(deny_file).read_text(encoding="utf-8").splitlines():
            pat = line.strip()
            if pat and not pat.startswith("#"):
                extra_patterns.append((re.compile(pat, re.I), f"denylist:{pat}"))

    all_patterns = GENERIC_LEAK_PATTERNS + extra_patterns
    text_exts = {".py", ".sh", ".md", ".toml", ".txt", ".yaml", ".yml", ".json"}
    skip_files = {Path(__file__).resolve()}

    hits: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in {"__pycache__", ".pytest_cache", "cache", "outputs"} for part in path.parts):
            continue
        if path.suffix not in text_exts and path.name not in {"LICENSE", ".gitignore"}:
            continue
        if path.resolve() in skip_files:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT)
        for lineno, line in enumerate(content.splitlines(), 1):
            if rel.as_posix() == "scripts/make_acl_tables.py" and line.lstrip().startswith("LEAKS = "):
                continue
            for rx, label in all_patterns:
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: [{label}] {line.strip()[:120]}")
    assert not hits, "Hygiene/anonymity violations found:\n" + "\n".join(hits[:40])
