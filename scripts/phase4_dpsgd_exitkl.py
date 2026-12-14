#!/usr/bin/env python3
"""Phase 4 P1: dense privacy-utility reference, Exit-KL regulariser on new settings, and a sender-level DP-SGD positive
control (all LoRA r16 on Ouro). Phase 0/1/2/3 files are imported read-only (the Exit-KL machinery is
phase2_mia_defense.py --mode kl_gate_reg; there is no separate phase2_kl_gate_reg.py).

--mode dense_ref   lambda = 0 reference curve (same recipe as Exit-KL: --loss-mode uniform_all, --unfreeze-gate 1, lr 2e-4)
    phase2_mia_defense.main runs unchanged with --kl-weight 0; in addition, features are extracted at non-integer epoch
    points (--eval-points, e.g. 0.25,0.5,0.75,1,1.25,1.5,2,3,5): the Phase 1 training loop is wrapped so that, at the
    first optimizer-step boundary >= frac x (micro-batches per epoch), the LoRA model is put in eval mode, Phase 1
    features are extracted (features_frac_<tag>_ep<f>.npz, not picked up by E0's integer-epoch regex), the exit KL to
    the base model is measured and training resumes. Ouro evaluation consumes no RNG, so the training trajectory is
    unchanged. Integer points are the regular Phase 2 epoch outputs (features_ft_<tag>_ep<e>.npz). Every point gets
    member / non-member NLL at r=R and quick E0 AUROCs -> the dense (member NLL -> LT AUROC) curve.
--mode exitkl      Exit-KL (--kl-weight 5) on Enron-10k (default Ouro-1.4B) or K1 (default Ouro-2.6B), --unfreeze-gate 0|1,
    multi-epoch (phase2 results_<loss>_gate<g>_kl<w>.json + features). If the matching dense_ref run exists, every
    epoch is also compared with the lambda = 0 curve at matched member NLL (linear interpolation, no extrapolation).
    Enron: phase1_mia_k123.build_data (k3_enron10k, seed 42, 1000 / 10000 requested) replaces the TOFU split in-memory.
--mode dpsgd       sender-level DP-SGD on Enron-10k (1000 member e-mails, ~576 member senders), Ouro-1.4B LoRA:
    privacy unit = one sender (all of its e-mails; add/remove adjacency). Each step draws a Poisson sample of senders
    with rate q = B_grp / N_grp (default B_grp = 32); for every sampled sender the LoRA gradient of the mean per-e-mail
    Phase 1 native loss (B = 1 forwards, gradients zeroed per sender -> no cross-sender accumulation) is clipped to
    L2 norm C (--clip-norm 1.0); the clipped gradients are summed, N(0, sigma^2 C^2 I) is added (seeded generator) and
    the sum is divided by B_grp (expected batch size, as the accountant assumes); then an AdamW step (wd 0.01). Empty
    Poisson draws still take a noise-only step. T = ceil(E_max / q) steps; "epoch" e = after ceil(e / q) steps.
    sigma is calibrated by bisection so that the analytic RDP accountant of the Poisson-subsampled Gaussian mechanism
    (Mironov et al. 2019; integer and fractional orders, alpha in [1.5, 512]) converted with the Balle et al. 2020 bound
    gives eps <= --target-eps at delta = --delta (1e-4) after T steps; the exact eps (and optimal alpha) at every
    evaluated epoch is recorded. --target-eps inf = clipping-only reference (sigma = 0).
    Runs inside phase1_mia_k123.main (base features, blind control, per-epoch features / attacks / results JSON):
    tag dpsgd_eps<e> -> results_dpsgd_eps<e>.json, features_ft_dpsgd_eps<e>_ep<k>.npz.
--mode account     print sigma / eps for --target-eps (comma list) given --n-groups, --group-batch, --dp-epochs (CPU).
--self-test        accountant unit tests against TF-Privacy reference values (CPU, no model).

Output dirs (default; K1 / K3 families for phase4_reeval / phase4_feature_ablation):
  dense_ref  <runs>/phase4_{k1|k3_enron10k}_denseref_<model>_<loss>_gate<g>_s<seed>
  exitkl     <runs>/phase4_{k1|k3_enron10k}_exitkl_<model>_kl<w>_gate<g>_s<seed>
  dpsgd      <runs>/phase4_k3_enron10k_dpsgd_eps<e>_ouro-1.4b_s<seed>
VRAM: LoRA on Ouro-1.4B ~ 6-8 GB; Ouro-2.6B with the extra no-grad base forward of Exit-KL ~ 12-14 GB; DP-SGD
(B = 1 forwards) ~ 5 GB.

Usage:
  python scripts/phase4_dpsgd_exitkl.py --self-test
  python scripts/phase4_dpsgd_exitkl.py --mode account --target-eps 2,4,8
  python scripts/phase4_dpsgd_exitkl.py --mode dense_ref --dataset enron --model ouro-1.4b --seed 0 --device cuda:0
  python scripts/phase4_dpsgd_exitkl.py --mode dense_ref --dataset k1 --model ouro-2.6b --seed 0
  python scripts/phase4_dpsgd_exitkl.py --mode exitkl --dataset enron --kl-weight 5 --unfreeze-gate 1 --seed 0
  python scripts/phase4_dpsgd_exitkl.py --mode exitkl --dataset k1 --model ouro-2.6b --kl-weight 5 --unfreeze-gate 0
  python scripts/phase4_dpsgd_exitkl.py --mode dpsgd --target-eps 8 --seed 0 --device cuda:1
  python scripts/phase4_dpsgd_exitkl.py --mode dpsgd --target-eps inf --seed 0
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4_common as pc  # noqa: E402

import numpy as np  # noqa: E402

DATASETS = {"k1": "k1_calibration", "enron": "k3_enron10k"}
DEFAULT_MODEL = {"k1": "ouro-2.6b", "enron": "ouro-1.4b"}
DP_ORDERS: Tuple[float, ...] = tuple([1.5 + 0.25 * i for i in range(42)] + [float(a) for a in range(12, 64)]
                                     + [64.0, 72.0, 80.0, 96.0, 112.0, 128.0, 160.0, 192.0, 224.0, 256.0, 320.0, 384.0,
                                        448.0, 512.0])  # fmt: skip


# ============================================================================================ RDP accountant


def _log_add(a: float, b: float) -> float:
    lo, hi = min(a, b), max(a, b)
    if lo == -math.inf:
        return hi
    return math.log1p(math.exp(lo - hi)) + hi


def _log_sub(a: float, b: float) -> float:
    if b > a:
        raise ValueError("_log_sub: b > a")
    if b == -math.inf:
        return a
    if a == b:
        return -math.inf
    try:
        return math.log(math.expm1(a - b)) + b
    except OverflowError:
        return a


def _log_comb_int(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _log_erfc(x: float) -> float:
    from scipy import special  # noqa: PLC0415

    return math.log(2.0) + float(special.log_ndtr(-x * math.sqrt(2.0)))


def _log_a_int(q: float, sigma: float, alpha: int) -> float:
    log_a = -math.inf
    for i in range(alpha + 1):
        log_coef = _log_comb_int(alpha, i) + i * math.log(q) + (alpha - i) * math.log1p(-q)
        log_a = _log_add(log_a, log_coef + (i * i - i) / (2.0 * sigma**2))
    return log_a


def _log_a_frac(q: float, sigma: float, alpha: float) -> float:
    from scipy import special  # noqa: PLC0415

    log_a0, log_a1 = -math.inf, -math.inf
    z0 = sigma**2 * math.log(1.0 / q - 1.0) + 0.5
    i = 0
    while True:
        coef = float(special.binom(alpha, i))
        if coef == 0.0:  # underflow far in the tail
            break
        log_coef = math.log(abs(coef))
        j = alpha - i
        log_t0 = log_coef + i * math.log(q) + j * math.log1p(-q)
        log_t1 = log_coef + j * math.log(q) + i * math.log1p(-q)
        log_e0 = math.log(0.5) + _log_erfc((i - z0) / (math.sqrt(2.0) * sigma))
        log_e1 = math.log(0.5) + _log_erfc((z0 - j) / (math.sqrt(2.0) * sigma))
        log_s0 = log_t0 + (i * i - i) / (2.0 * sigma**2) + log_e0
        log_s1 = log_t1 + (j * j - j) / (2.0 * sigma**2) + log_e1
        if coef > 0:
            log_a0, log_a1 = _log_add(log_a0, log_s0), _log_add(log_a1, log_s1)
        else:
            log_a0, log_a1 = _log_sub(log_a0, log_s0), _log_sub(log_a1, log_s1)
        i += 1
        if max(log_s0, log_s1) < -30 or i > 100_000:
            break
    return _log_add(log_a0, log_a1)


def rdp_subsampled_gaussian(q: float, sigma: float, alpha: float) -> float:
    """RDP of one step of the Poisson-subsampled Gaussian mechanism (noise multiplier sigma, sampling rate q)."""
    if q == 0:
        return 0.0
    if sigma == 0:
        return math.inf
    if math.isinf(alpha):
        return math.inf
    if q == 1.0:
        return alpha / (2.0 * sigma**2)
    if float(alpha).is_integer():
        return _log_a_int(q, sigma, int(alpha)) / (alpha - 1.0)
    return _log_a_frac(q, sigma, float(alpha)) / (alpha - 1.0)


def compute_rdp(q: float, sigma: float, steps: int, orders: Sequence[float] = DP_ORDERS) -> np.ndarray:
    return np.array([rdp_subsampled_gaussian(q, sigma, a) for a in orders], dtype=np.float64) * steps


def eps_from_rdp(orders: Sequence[float], rdp: Sequence[float], delta: float) -> Tuple[float, Optional[float]]:
    """(eps, optimal alpha): eps = min_alpha rdp - (log delta + log alpha) / (alpha - 1) + log((alpha - 1) / alpha)."""
    o, r = np.asarray(orders, dtype=np.float64), np.asarray(rdp, dtype=np.float64)
    ok = np.isfinite(o) & np.isfinite(r) & (o > 1)
    if not ok.any():
        return math.inf, None
    o, r = o[ok], r[ok]
    eps = r - (np.log(delta) + np.log(o)) / (o - 1) + np.log((o - 1) / o)
    i = int(np.nanargmin(eps))
    return float(max(eps[i], 0.0)), float(o[i])


def dp_epsilon(q: float, sigma: float, steps: int, delta: float, orders: Sequence[float] = DP_ORDERS):
    if sigma == 0:
        return math.inf, None
    if steps == 0:
        return 0.0, None
    return eps_from_rdp(orders, compute_rdp(q, sigma, steps, orders), delta)


def calibrate_sigma(target_eps: float, delta: float, q: float, steps: int, tol: float = 1e-4) -> Tuple[float, float, Optional[float]]:
    """Smallest sigma (bisection, relative tol) with eps(sigma) <= target_eps; returns (sigma, exact eps, alpha*)."""
    if math.isinf(target_eps):
        return 0.0, math.inf, None
    f = lambda s: dp_epsilon(q, s, steps, delta)[0]  # noqa: E731
    lo, hi = 0.5, 2.0
    while f(hi) > target_eps:
        lo, hi = hi, hi * 2
        if hi > 1e4:
            raise ValueError("sigma search diverged")
    while lo > 0.05 and f(lo) <= target_eps:
        lo /= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > target_eps:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * hi:
            break
    eps, alpha = dp_epsilon(q, hi, steps, delta)
    return hi, eps, alpha


def dp_steps(epochs: float, q: float) -> int:
    return int(math.ceil(epochs / q - 1e-9))


def fin(x: Optional[float]):
    """JSON-safe number: +inf -> "inf" (json.dumps would write a non-standard Infinity literal)."""
    if x is None:
        return None
    return "inf" if math.isinf(x) else float(x)


def self_test() -> None:
    """TF-Privacy rdp_accountant_test reference values + structural checks."""
    ok = True

    def check(name: str, cond: bool, detail: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"[self-test] {'PASS' if cond else 'FAIL'} {name}: {detail}", flush=True)

    v = compute_rdp(0.1, 2.0, 10, [5.0])[0]
    check("tf_scalar", abs(v - 0.07737) < 1e-5, f"compute_rdp(q=0.1, sigma=2, T=10, alpha=5) = {v:.6f} (ref 0.07737)")
    orders = [1.5, 2.5, 5.0, 50.0, 100.0, math.inf]
    ref = [6.5007e-04, 1.0854e-03, 2.1808e-03, 2.3846e-02, 1.6742e02, math.inf]
    got = compute_rdp(0.01, 2.5, 50, orders)
    rel = [abs(g - r) / r for g, r in zip(got[:-1], ref[:-1])]
    check("tf_sequence", max(rel) < 1e-3 and math.isinf(got[-1]),
          f"compute_rdp(0.01, 2.5, 50, {orders[:-1]}+[inf]) = {np.array2string(got, precision=5)} (max rel err {max(rel):.1e})")  # fmt: skip
    a = 7.0
    check("q1_closed_form", abs(compute_rdp(1.0, 1.3, 3, [a])[0] - 3 * a / (2 * 1.3**2)) < 1e-12, "q = 1 -> T alpha / (2 sigma^2)")
    i4, f4 = rdp_subsampled_gaussian(0.05, 0.9, 4.0), rdp_subsampled_gaussian(0.05, 0.9, 4.0 + 1e-6)
    check("int_frac_continuity", abs(i4 - f4) / i4 < 1e-4, f"alpha 4 (int) {i4:.6e} vs 4+1e-6 (frac) {f4:.6e}")
    es = [dp_epsilon(256 / 60000, s, dp_steps(60, 256 / 60000), 1e-5)[0] for s in (0.8, 1.1, 1.5)]
    check("monotone_in_sigma", es[0] > es[1] > es[2], f"eps(sigma = 0.8, 1.1, 1.5) = {[round(e, 3) for e in es]}")
    check("mnist_dpsgd", 2.5 < es[1] < 3.3, f"N=60000, B=256, sigma=1.1, 60 epochs, delta=1e-5 -> eps {es[1]:.3f} (~2.9-3.0)")
    q, T = 32 / 576, dp_steps(5, 32 / 576)
    for tgt in (2.0, 4.0, 8.0):
        s, e, al = calibrate_sigma(tgt, 1e-4, q, T)
        check(f"calibrate_eps{tgt:g}", e <= tgt and e > 0.99 * tgt,
              f"q={q:.4f}, T={T}: sigma {s:.4f} -> eps {e:.4f} (alpha* {al})")  # fmt: skip
    if not ok:
        raise SystemExit("[self-test] FAILED")
    print("[self-test] all accountant checks passed", flush=True)


# ============================================================================================ shared helpers


def enron_split_items(m, build_fn=None) -> Tuple[list, list]:
    """Phase 1 Enron-10k split exactly as phase1_mia_k123.build_data(k3_enron10k) with the Phase 1 defaults."""
    ns = argparse.Namespace(mode="k3_enron10k", k3_members=1000, k3_nonmembers=10000, qas_per_author=4)
    return (build_fn or m.build_data)(ns)


def sibling_base(runs: Path, ds: str, model: str, seed: int, E: List[int]) -> Optional[Path]:
    """Ouro base features (seed-independent): same-seed main run first, then seed-0 baseline run, then any seed."""
    mode = DATASETS["k1" if ds == "k1" else "enron"]
    stem = f"phase4_k1_{model}" if ds == "k1" else f"phase4_k3_enron10k_{model}"
    p13 = runs / (f"phase1_k1_{model}" if ds == "k1" else f"phase3_k3_enron10k_{model}")
    match = {"max_len": 256}
    match.update({"qas_per_author": 4} if ds == "k1" else {"k3_members": 1000, "k3_nonmembers": 10000})
    cands = [runs / f"{stem}_s{seed}", p13] + [runs / f"{stem}_s{s}" for s in range(10) if s != seed]
    return pc.find_sibling_base(cands, model=model, mode=mode, E=E, seed=None, match=match)


def run_phase2(argv: Sequence) -> None:
    import phase2_mia_defense as p2m  # noqa: PLC0415  (read-only)

    old = sys.argv
    sys.argv = ["phase2_mia_defense.py"] + [str(a) for a in argv]
    print("[phase4] phase2_mia_defense " + " ".join(sys.argv[1:]), flush=True)
    try:
        p2m.main()
    finally:
        sys.argv = old
        p2m.p1m.train_loss = p2m._ORIG_TRAIN_LOSS  # p2m.main leaves its patches installed
        p2m.p1m.get_peft_model = p2m._ORIG_GET_PEFT_MODEL
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def label_key(lbl: str) -> float:
    return float(lbl)


def curve_from_scores(q: dict, util: Dict[str, dict]) -> List[dict]:
    rows = []
    for lbl, v in sorted(q.get("epochs", {}).items(), key=lambda kv: label_key(kv[0])):
        u = util.get(lbl) or {}
        rows.append({"epoch": label_key(lbl), "member_nll_rR": v.get("member_nll_rR"), "nonmember_nll_rR": v.get("nonmember_nll_rR"),
                     "nll_gap_rR": (v["nonmember_nll_rR"] - v["member_nll_rR"]) if v.get("member_nll_rR") is not None else None,
                     "looptrace_full_auroc": v["looptrace_full_auroc"], "best_single_any": v["best_single_any"],
                     "best_single_any_auroc": v["best_single_any_auroc"], "bb_loss_auroc": v["bb_loss_auroc"],
                     "bb_minkpp20_auroc": v["bb_minkpp20_auroc"], "delta_best": v["delta_best"],
                     "did_best": v.get("did_best"), "exit_kl": u.get("exit_kl"),
                     "nonmember_nll_rR_increase_vs_base": u.get("nonmember_nll_rR_increase_vs_base")})  # fmt: skip
    return rows


def matched_comparison(points: List[dict], ref_curve: List[dict]) -> List[dict]:
    """Interpolate the lambda = 0 curve (x = member NLL at r=R) at each point's member NLL (no extrapolation)."""
    ref = sorted([r for r in ref_curve if r.get("member_nll_rR") is not None], key=lambda r: r["member_nll_rR"])
    if len(ref) < 2:
        return []
    x = np.array([r["member_nll_rR"] for r in ref])
    out = []
    for p in points:
        xm = p.get("member_nll_rR")
        ent = {"epoch": p["epoch"], "member_nll_rR": xm}
        if xm is None or not (x[0] <= xm <= x[-1]):
            ent["status"] = "outside the lambda=0 curve range (no extrapolation)"
            out.append(ent)
            continue
        ent["status"] = "interpolated"
        for k in ("looptrace_full_auroc", "best_single_any_auroc", "bb_loss_auroc", "nonmember_nll_rR"):
            yr = np.array([r[k] for r in ref], dtype=float)
            ent[f"ref_{k}"] = float(np.interp(xm, x, yr))
            if p.get(k) is not None:
                ent[f"diff_{k}"] = float(p[k] - ent[f"ref_{k}"])
        out.append(ent)
    return out


# ============================================================================================ fractional-epoch evaluation


class FracEval:
    """Wraps phase1_mia_k123.train_lora / the active train_loss to extract features at non-integer epoch points."""

    def __init__(self, points: Sequence[float], out_dir: Path, exit_kl: bool):
        self.points = sorted({float(p) for p in points if abs(p - round(p)) > 1e-9})
        self.out_dir, self.exit_kl = out_dir, exit_kl
        self.sched: Dict[int, float] = {}
        self.calls = 0
        self.records: Dict[str, dict] = {}
        self.ctx: dict = {}

    def wrap_build_data(self, orig):
        def build_data(args):
            tr, ev = orig(args)
            self.ctx["eval_items"] = ev
            return tr, ev

        return build_data

    def wrap_train_lora(self, orig, m):
        def train_lora(adapter, items, epochs, lr, args, on_epoch=None, save_dir=None):
            enc = [e for e in m.encode_texts(adapter, [it.prompt for it in items], args.max_len) if len(e) >= 4]
            ouro_like = adapter.arch in ("ouro", "parcae")
            bs, accum = (args.train_bs, args.grad_accum) if ouro_like else (1, args.train_bs * args.grad_accum)
            n_micro = int(math.ceil(len(enc) / bs))
            self.ctx.update(adapter=adapter, args=args, bs=bs, accum=accum, n_micro=n_micro, n_enc=len(enc), epochs=epochs)
            for f in self.points:
                e, frac = int(math.floor(f)), f - math.floor(f)
                if e + 1 > epochs:
                    print(f"[frac] point {f:g} beyond the trained epochs ({epochs}); skipped", flush=True)
                    continue
                k = min(int(math.ceil(frac * n_micro / accum)) * accum, n_micro)
                if k >= n_micro:
                    print(f"[frac] point {f:g} rounds to the end of epoch {e + 1}; skipped", flush=True)
                    continue
                self.sched[e * n_micro + k] = f
                self.records[f"{f:g}"] = {"epoch_point": f, "micro_batches_done_in_epoch": k, "n_micro_per_epoch": n_micro,
                                          "achieved_fraction": e + k / n_micro, "optimizer_steps_in_epoch": k // accum}  # fmt: skip
            print(f"[frac] {len(enc)} train sequences, {n_micro} micro-batches / epoch (bs {bs}, accum {accum}); "
                  f"schedule {sorted(self.sched.items())}", flush=True)  # fmt: skip
            out = orig(adapter, items, epochs, lr, args, on_epoch=on_epoch, save_dir=save_dir)
            if self.calls != epochs * n_micro:
                raise AssertionError(f"train_loss called {self.calls} times, expected {epochs * n_micro}")
            done = {lbl for lbl, r in self.records.items() if "features" in r}
            if done != set(self.records):
                raise AssertionError(f"fractional points not evaluated: {sorted(set(self.records) - done)}")
            return out

        return train_lora

    def wrap_loss(self, orig):
        def train_loss(adapter, peft_model, seqs, pad, args, gate_loss):
            c = self.calls
            n_micro, bs, n_enc = self.ctx["n_micro"], self.ctx["bs"], self.ctx["n_enc"]
            j = c % n_micro
            want = bs if j < n_micro - 1 else n_enc - bs * (n_micro - 1)
            if len(seqs) != want:
                raise AssertionError(f"micro-batch {c}: {len(seqs)} sequences, expected {want} (schedule out of sync)")
            if c in self.sched:
                self.evaluate(peft_model, self.sched[c])
            self.calls += 1
            return orig(adapter, peft_model, seqs, pad, args, gate_loss)

        return train_loss

    def evaluate(self, peft_model, f: float) -> None:
        import phase2_mia_defense as p2m  # noqa: PLC0415
        import torch  # noqa: PLC0415

        m = pc.p1m()
        adapter, args = self.ctx["adapter"], self.ctx["args"]
        E = [int(s) for s in args.steps.split(",")] if args.steps else list(m.DEFAULT_STEPS[adapter.arch])
        R = max(E)
        tag = self.ctx["tag"]
        t0 = time.time()
        peft_model.eval()
        try:
            ft = m.extract_features(adapter, self.ctx["eval_items"], E, R, args, f"FT features ep{f:g}")
            path = self.out_dir / f"features_frac_{tag}_ep{f:g}.npz"
            ft.save(path)
            rec = self.records[f"{f:g}"]
            rec["features"] = str(path)
            if self.exit_kl and p2m.STATE.get("peft_model") is not None:
                rec.update(p2m.exit_kl_eval(adapter, p2m.STATE["peft_model"], p2m.STATE.get("frozen_gate"),
                                            self.ctx["eval_items"], args, R))  # fmt: skip
                if p2m.STATE.get("gate_snapshot") is not None:
                    rec["gate_delta_norm"] = p2m.gate_delta_norm(adapter, p2m.STATE["gate_snapshot"])
        finally:
            peft_model.train()
            torch.cuda.empty_cache()
        print(f"[frac] epoch point {f:g}: features saved ({time.time() - t0:.0f}s)", flush=True)


# ============================================================================================ dense_ref / exitkl


def run_kl(cli) -> None:
    import phase2_mia_defense as p2m  # noqa: PLC0415

    m = pc.p1m()
    runs = pc.runs_dir()
    ds = "k1" if cli.dataset == "k1" else "k3_enron10k"
    model = cli.model or DEFAULT_MODEL[cli.dataset]
    w = 0.0 if cli.mode == "dense_ref" else float(cli.kl_weight)
    g = int(cli.unfreeze_gate)
    tag = f"{cli.loss_mode}_gate{g}_kl{w:g}"
    if cli.mode == "dense_ref":
        pts_s = cli.eval_points or ("0.25,0.5,0.75,1,1.25,1.5,2,3" if ds == "k1" else "0.25,0.5,0.75,1,1.25,1.5,2,3,5")
        name = f"phase4_{ds}_denseref_{model}_{cli.loss_mode}_gate{g}_s{cli.seed}"
    else:
        pts_s = cli.eval_points or ("1,2,3" if ds == "k1" else "1,2,3,5")
        name = f"phase4_{ds}_exitkl_{model}_kl{w:g}_gate{g}_s{cli.seed}"
    points = sorted({float(x) for x in pts_s.split(",") if x.strip()})
    int_eps = sorted({int(round(p)) for p in points if abs(p - round(p)) < 1e-9} | {int(math.ceil(max(points)))})
    out_dir = Path(cli.out_dir) if cli.out_dir else runs / name
    out_dir.mkdir(parents=True, exist_ok=True)
    E = list(m.DEFAULT_STEPS["ouro"])
    base = None if cli.no_base_link else sibling_base(runs, ds, model, cli.seed, E)
    print(f"[{cli.mode}] {ds} {model} tag {tag} | points {points} (integer epochs {int_eps}) | base {base} -> {out_dir}", flush=True)

    frac = FracEval(points, out_dir, exit_kl=not cli.no_frac_exit_kl)
    frac.ctx["tag"] = tag
    orig_build, orig_train, orig_kl = m.build_data, m.train_lora, p2m.kl_train_loss

    def build(args):
        return enron_split_items(m, orig_build) if cli.dataset == "enron" else orig_build(args)

    m.build_data = frac.wrap_build_data(build)
    m.train_lora = frac.wrap_train_lora(orig_train, m)
    p2m.kl_train_loss = frac.wrap_loss(orig_kl)  # p2m.main installs p1m.train_loss = kl_train_loss (looked up at call time)
    argv = ["--mode", "kl_gate_reg", "--model", model, "--device", cli.device, "--out-dir", out_dir, "--seed", cli.seed,
            "--epochs", ",".join(map(str, int_eps)), "--lr", repr(cli.lr), "--kl-weight", repr(w), "--loss-mode", cli.loss_mode,
            "--unfreeze-gate", g, "--gate-loss", cli.gate_loss, "--batch-size", cli.batch_size or (8 if ds == "k1" else 16),
            "--max-len", 256, "--blind-control"]  # fmt: skip
    if base is not None:
        argv += ["--base-cache", base]
    if cli.save_lora:
        argv.append("--save-lora")
    try:
        run_phase2(argv)
    finally:
        m.build_data, m.train_lora, p2m.kl_train_loss = orig_build, orig_train, orig_kl

    # ---------------- scoring of every point (integer: Phase 2 outputs; fractional: features_frac_*)
    jp = out_dir / f"results_{tag}.json"
    js = json.loads(jp.read_text())
    base_path = Path(js["config"]["base_cache"])
    files = {f"{e}": out_dir / f"features_ft_{tag}_ep{e}.npz" for e in int_eps}
    files.update({lbl: Path(r["features"]) for lbl, r in frac.records.items()})
    files = dict(sorted(files.items(), key=lambda kv: label_key(kv[0])))
    util: Dict[str, dict] = {}
    basef = m.Feats.load(base_path)
    for lbl, fp in files.items():
        util[lbl] = p2m.nll_utility(m.Feats.load(fp), basef, E)
        if lbl in frac.records:
            util[lbl].update({k: v for k, v in frac.records[lbl].items() if k.startswith(("exit_kl", "exp_exit", "gate_delta"))})
        elif lbl in (js.get("epochs") or {}):
            util[lbl].update({k: v for k, v in js["epochs"][lbl]["utility"].items() if k.startswith(("exit_kl", "exp_exit"))})
    q = pc.score_feature_files(files, base_path, seed=cli.seed, n_jobs=cli.n_jobs, C=float(js["config"].get("lr_c", 0.3)),
                               n_splits=int(js["config"].get("n_folds", 5)))  # fmt: skip
    curve = curve_from_scores(q, util)
    block: dict = {"script": "phase4_dpsgd_exitkl", "mode": cli.mode, "dataset": cli.dataset, "kl_weight": w,
                   "eval_points": points, "fractional_points": frac.records, "utility_by_point": util, "quick_e0": q,
                   "curve": curve, "base_linked_from": str(base) if base else None}  # fmt: skip
    if cli.mode == "exitkl":
        ref_dir = runs / f"phase4_{ds}_denseref_{model}_{cli.loss_mode}_gate{g}_s{cli.seed}"
        ref_js = ref_dir / f"results_{cli.loss_mode}_gate{g}_kl0.json"
        if ref_js.exists():
            ref_curve = (json.loads(ref_js.read_text()).get("phase4") or {}).get("curve") or []
            block["matched_vs_dense_ref"] = {"ref": str(ref_js), "rows": matched_comparison(curve, ref_curve)}
        else:
            block["matched_vs_dense_ref"] = {"ref": str(ref_js), "rows": [], "status": "dense_ref run not found (yet)"}
    if cli.dataset == "enron":
        js["reference_phase1_k2"] = None  # p2m attaches the TOFU K2 reference; meaningless on Enron
    js.setdefault("config", {}).update(dataset=cli.dataset, phase4_mode=cli.mode)
    js["phase4"] = block
    pc.write_json_atomic(js, jp)
    for r in curve:
        print(f"[{cli.mode}] ep {r['epoch']:g}: member NLL {r['member_nll_rR']:.4f} non {r['nonmember_nll_rR']:.4f} | LT "
              f"{r['looptrace_full_auroc']:.4f} best {r['best_single_any_auroc']:.4f} | exit-KL {r['exit_kl']}", flush=True)  # fmt: skip
    print(f"[{cli.mode}] -> {jp}")


# ============================================================================================ DP-SGD


def make_dp_trainer(cli, state: dict):
    import torch  # noqa: PLC0415

    m = pc.p1m()

    def dp_train(adapter, items, epochs: int, lr: float, args, on_epoch=None, save_dir=None) -> dict:
        if adapter.arch != "ouro":
            raise SystemExit("DP-SGD control is implemented for Ouro")
        model, tok, dev = adapter.model, adapter.tokenizer, adapter.device
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except (ValueError, NotImplementedError, AttributeError, TypeError) as e:
            print(f"[dp] gradient checkpointing unavailable ({e})", flush=True)
        cfg = m.LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
                           target_modules=m.LORA_TARGETS["ouro"])  # fmt: skip
        peft_model = m.get_peft_model(model, cfg)
        params = [p for p in peft_model.parameters() if p.requires_grad]
        n_params = int(sum(p.numel() for p in params))
        if any(p.dtype != torch.float32 for p in params):
            raise AssertionError(f"LoRA parameters are not fp32: {sorted({str(p.dtype) for p in params})}")
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cli.weight_decay)

        enc = m.encode_texts(adapter, [it.prompt for it in items], args.max_len)
        groups: Dict[str, List[List[int]]] = {}
        n_short = 0
        for it, e in zip(items, enc):
            if len(e) < 4:
                n_short += 1
                continue
            groups.setdefault(it.entity_id or it.item_id, []).append(e)
        senders = sorted(groups)
        N, B, C = len(senders), int(cli.group_batch), float(cli.clip_norm)
        q = B / N
        T = dp_steps(epochs, q)
        sigma, eps_T, alpha_T = calibrate_sigma(cli.target_eps_value, cli.delta, q, T)
        sizes = np.array([len(groups[s]) for s in senders])
        print(f"[dp] {N} sender groups ({sizes.sum()} e-mails, sizes {np.bincount(sizes).tolist()}), q = {B}/{N} = {q:.4f}, "
              f"T = {T} steps for {epochs} epochs | C {C} | sigma {sigma:.4f} -> eps {eps_T:.4f} at delta {cli.delta:g} "
              f"(alpha* {alpha_T}) | LoRA params {n_params:,}", flush=True)  # fmt: skip
        eval_at = {dp_steps(e, q): e for e in range(1, epochs + 1)}
        rng = np.random.default_rng(cli.seed + 1_000_003)  # Poisson sampling stream
        gen = torch.Generator(device=dev)
        gen.manual_seed(cli.seed + 7919)  # Gaussian noise stream
        buf = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        log: dict = {"method": "sender-level DP-SGD (Poisson subsampling, per-sender clipping, Gaussian noise), LoRA",
                     "privacy_unit": "Enron sender entity (all of its member e-mails); add/remove adjacency",
                     "n_groups": N, "group_sizes_hist": np.bincount(sizes).tolist(), "n_emails": int(sizes.sum()),
                     "n_dropped_short": n_short, "group_batch_expected": B, "q": q, "steps_total": T,
                     "clip_norm": C, "noise_multiplier": sigma, "delta": cli.delta, "target_eps": fin(cli.target_eps_value),
                     "eps_total": fin(eps_T), "alpha_opt_total": alpha_T, "orders": list(DP_ORDERS),
                     "accountant": "RDP of the Poisson-subsampled Gaussian (Mironov et al. 2019) + Balle et al. 2020 conversion",
                     "optimizer": {"name": "AdamW", "lr": lr, "weight_decay": cli.weight_decay}, "lora_params": n_params,
                     "per_email_loss": "Phase 1 native Ouro loss, B = 1 (no padding); sender loss = mean over its e-mails",
                     "normalisation": "sum of clipped sender gradients + noise, divided by the expected batch B",
                     "epoch_losses": [], "per_epoch": {}}  # fmt: skip
        win = {"loss": 0.0, "n_emails": 0, "norms": [], "n_clip": 0, "batch_sizes": []}
        t0 = time.time()
        peft_model.train()
        for t in range(1, T + 1):
            sel = [senders[i] for i in np.flatnonzero(rng.random(N) < q)]
            for b in buf:
                b.zero_()
            for s in sel:
                seqs = groups[s]
                opt.zero_grad(set_to_none=True)
                for x in seqs:
                    ids = torch.tensor([x], dtype=torch.long, device=dev)
                    loss = peft_model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids, use_cache=False).loss
                    (loss / len(seqs)).backward()
                    win["loss"] += float(loss.detach())
                    win["n_emails"] += 1
                with torch.no_grad():
                    gs = [p.grad for p in params if p.grad is not None]
                    gn = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x) for x in gs]))) if gs else 0.0
                    coef = min(1.0, C / (gn + 1e-12))
                    for b, p in zip(buf, params):
                        if p.grad is not None:
                            b.add_(p.grad, alpha=coef)
                win["norms"].append(gn)
                win["n_clip"] += int(gn > C)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for b, p in zip(buf, params):
                    if sigma > 0:
                        b.add_(torch.randn(b.shape, generator=gen, device=dev, dtype=torch.float32), alpha=sigma * C)
                    p.grad = b / B
            opt.step()
            opt.zero_grad(set_to_none=True)
            win["batch_sizes"].append(len(sel))
            if t % 10 == 0:
                print(f"[dp] step {t}/{T} | senders {len(sel)} | loss {win['loss'] / max(win['n_emails'], 1):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
            if t in eval_at:
                ep = eval_at[t]
                eps_t, alpha_t = dp_epsilon(q, sigma, t, cli.delta)
                ent = {"step": t, "eps": fin(eps_t), "alpha_opt": alpha_t, "train_loss": win["loss"] / max(win["n_emails"], 1),
                       "n_emails_seen": win["n_emails"], "mean_batch_senders": float(np.mean(win["batch_sizes"])),
                       "sender_grad_norm_mean": float(np.mean(win["norms"])) if win["norms"] else None,
                       "sender_grad_norm_p90": float(np.percentile(win["norms"], 90)) if win["norms"] else None,
                       "frac_senders_clipped": win["n_clip"] / max(len(win["norms"]), 1), "elapsed_s": time.time() - t0}  # fmt: skip
                log["epoch_losses"].append(ent["train_loss"])
                log["per_epoch"][str(ep)] = ent
                print(f"[dp] epoch {ep} (step {t}): eps {eps_t:.4f} | loss {ent['train_loss']:.4f} | clipped "
                      f"{ent['frac_senders_clipped']:.0%} of senders", flush=True)  # fmt: skip
                win = {"loss": 0.0, "n_emails": 0, "norms": [], "n_clip": 0, "batch_sizes": []}
                peft_model.eval()
                if on_epoch is not None:
                    on_epoch(ep)
                peft_model.train()
        if save_dir is not None:
            peft_model.save_pretrained(save_dir)
        del opt, buf
        torch.cuda.empty_cache()
        state["log"] = log
        return log

    return dp_train


def run_dpsgd(cli) -> None:
    import torch  # noqa: PLC0415

    m = pc.p1m()
    runs = pc.runs_dir()
    model = cli.model or "ouro-1.4b"
    if model != "ouro-1.4b":
        raise SystemExit("--mode dpsgd: Ouro-1.4B only (pre-registered)")
    tgt = cli.target_eps.strip().lower()
    if "," in tgt:
        raise SystemExit("--mode dpsgd takes a single --target-eps (one run per epsilon)")
    cli.target_eps_value = math.inf if tgt in ("inf", "infinity") else float(tgt)
    tag = f"dpsgd_eps{cli.target_eps_value:g}"
    ep_list = sorted({int(e) for e in (cli.epochs or "1,2,3,4,5").split(",")})
    out_dir = Path(cli.out_dir) if cli.out_dir else runs / f"phase4_k3_enron10k_{tag}_{model}_s{cli.seed}"
    E = list(m.DEFAULT_STEPS["ouro"])
    base = None if cli.no_base_link else sibling_base(runs, "k3_enron10k", model, cli.seed, E)
    if base is not None:
        pc.link_base(out_dir, base)
    print(f"[dp] target eps {cli.target_eps_value:g} delta {cli.delta:g} | epochs {ep_list} -> {out_dir}", flush=True)

    state: dict = {}
    orig_train, orig_parse = m.train_lora, m.parse_args

    def parse_dp():
        a = orig_parse()
        a.loss_mode = tag  # results_dpsgd_eps<e>.json / features_ft_dpsgd_eps<e>_ep<k>.npz
        return a

    m.train_lora = make_dp_trainer(cli, state)
    m.parse_args = parse_dp
    argv = ["--mode", "k3_enron10k", "--model", model, "--device", cli.device, "--out-dir", out_dir, "--seed", cli.seed,
            "--steps", pc.steps_str(E), "--epochs", ",".join(map(str, ep_list)), "--lr", repr(cli.lr),
            "--batch-size", cli.batch_size or 16, "--max-len", 256]  # fmt: skip
    if cli.save_lora:
        argv.append("--save-lora")
    try:
        pc.run_phase1(argv)
    finally:
        m.train_lora, m.parse_args = orig_train, orig_parse
    if "log" not in state:
        raise RuntimeError("DP-SGD trainer did not run")
    torch.cuda.empty_cache()
    base_path = pc.resolved_base_of(out_dir, max(E))
    block: dict = {"script": "phase4_dpsgd_exitkl", "mode": "dpsgd", "dp": {k: v for k, v in state["log"].items() if k != "orders"},
                   "base_linked_from": str(base) if base else None,
                   "utility_by_epoch": pc.nll_by_epoch(out_dir, tag, base_path) if base_path else None}  # fmt: skip
    if not cli.no_quick_e0:
        block["quick_e0"] = pc.quick_e0(out_dir, tag, seed=cli.seed, n_jobs=cli.n_jobs, base_path=base_path)
    pc.augment_results(out_dir, tag, block, base_cache=base,
                       config_updates={"dataset": "enron", "dp_target_eps": fin(cli.target_eps_value), "dp_delta": cli.delta,
                                       "dp_noise_multiplier": state["log"]["noise_multiplier"],
                                       "dp_eps_total": state["log"]["eps_total"]})  # fmt: skip


def run_account(cli) -> None:
    q = cli.group_batch / cli.n_groups
    T = dp_steps(cli.dp_epochs, q)
    print(f"[account] N_grp {cli.n_groups}, B_grp {cli.group_batch} -> q {q:.4f}; {cli.dp_epochs:g} epochs -> T {T}; delta {cli.delta:g}")
    for e in cli.target_eps.split(","):
        tv = math.inf if e.strip().lower() in ("inf", "infinity") else float(e)
        s, eps, a = calibrate_sigma(tv, cli.delta, q, T)
        per = {k: round(dp_epsilon(q, s, dp_steps(k, q), cli.delta)[0], 4) for k in range(1, int(math.ceil(cli.dp_epochs)) + 1)}
        print(f"[account] target eps {tv:g}: sigma {s:.4f} -> eps {eps:.4f} (alpha* {a}); eps by epoch {per}")


# ============================================================================================ main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("dense_ref", "exitkl", "dpsgd", "account"), default=None)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dataset", default="enron", choices=tuple(DATASETS))
    p.add_argument("--model", default=None, help="default: k1 -> ouro-2.6b, enron -> ouro-1.4b (dpsgd: ouro-1.4b)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--lr", type=float, default=None, help="default 2e-4 (dense_ref / exitkl), 5e-4 (dpsgd)")
    p.add_argument("--save-lora", action="store_true")
    p.add_argument("--no-base-link", action="store_true")
    p.add_argument("--no-quick-e0", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=None, help="feature-extraction batch (default k1 8, enron 16)")
    # dense_ref / exitkl
    p.add_argument("--eval-points", default=None,
                   help="dense_ref: epoch points incl. fractions (default k1 0.25,..,3; enron 0.25,..,5); exitkl: epochs")  # fmt: skip
    p.add_argument("--kl-weight", type=float, default=5.0)
    p.add_argument("--unfreeze-gate", type=int, default=1, choices=(0, 1))
    p.add_argument("--loss-mode", default="uniform_all", choices=("uniform_all", "expected_exit", "last_step", "native"))
    p.add_argument("--gate-loss", default="auto", choices=("auto", "none", "adaptive"))
    p.add_argument("--no-frac-exit-kl", action="store_true", help="skip the exit-KL measurement at fractional points")
    # dpsgd / account
    p.add_argument("--target-eps", default="8", help="dpsgd: one value (or inf); account: comma list")
    p.add_argument("--delta", type=float, default=1e-4)
    p.add_argument("--group-batch", type=int, default=32, help="expected senders per step B_grp (q = B_grp / N_grp)")
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--epochs", default=None, help="dpsgd evaluated epochs (default 1,2,3,4,5)")
    p.add_argument("--n-groups", type=int, default=576, help="account: number of sender groups")
    p.add_argument("--dp-epochs", type=float, default=5.0, help="account: epochs")
    a = p.parse_args()
    if not a.self_test and a.mode is None:
        p.error("--mode is required (or --self-test)")
    if a.lr is None:
        a.lr = 5e-4 if a.mode == "dpsgd" else 2e-4
    if a.mode == "dpsgd" and a.dataset != "enron":
        p.error("--mode dpsgd is defined on --dataset enron")
    return a


def main() -> None:
    cli = parse_args()
    if cli.self_test:
        self_test()
        if cli.mode is None:
            return
    if cli.mode == "account":
        run_account(cli)
    elif cli.mode == "dpsgd":
        run_dpsgd(cli)
    else:
        run_kl(cli)


if __name__ == "__main__":
    main()
