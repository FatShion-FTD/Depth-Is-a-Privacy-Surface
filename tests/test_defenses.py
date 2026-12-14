"""Phase 2 defenses: CPU-only synthetic unit tests (no model weights, a few seconds).

    pytest -q tests/test_defenses.py
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from loop_privacy.defenses import (
    ExitLog,
    LinearRiskGate,
    LoopNullStack,
    LowRankEraser,
    MLPProbeConfig,
    PrivacyGatedHaltingController,
    StepBatch,
    auc_score,
    calibrate_threshold,
    evaluate_representation_erasure,
    fit_eraser,
    fit_loopnull,
    linear_signal,
    make_group_folds,
    mlp_oof_scores,
    next_token_kl,
    ouro_exit_policy,
    pareto_mask,
    ridge_oof_scores,
    token_weighted_exit,
)
from loop_privacy.defenses.loopnull import _fold_transform

TINY_MLP = MLPProbeConfig(hidden=32, epochs=150, pca_dim=16, n_seeds=1)


def _anisotropic(rng, n, D, scale=3.0):
    L = rng.normal(size=(D, D)) * np.linspace(scale, 0.2, D)
    return rng.normal(size=(n, D)) @ L.T, L


def _binary_concept(rng, n=600, D=12, shift=1.0):
    X, L = _anisotropic(rng, n, D)
    y = rng.integers(0, 2, n)
    delta = L @ rng.normal(size=D)
    return X + shift * np.outer(y, delta) / np.linalg.norm(delta) * 3.0, y


# ============================================================================================ low-rank closure


def test_lowrank_closure_idempotent_and_matches_dense():
    rng = np.random.default_rng(0)
    X, y = _binary_concept(rng, D=10)
    e = fit_eraser(X, y, rank=3, n_boot=4, second_order=True, seed=0).eraser
    assert e.rank == 3
    assert torch.allclose(e.U.T @ e.A, torch.eye(3, dtype=torch.float64), atol=1e-9)  # U^T A = I
    x = torch.as_tensor(rng.normal(size=(50, 10)))
    rx = e(x)
    assert torch.allclose(e(rx), rx, atol=1e-10)  # idempotent
    P = e.dense()
    assert torch.allclose(P @ P, P, atol=1e-10)
    assert torch.allclose(rx, (x - e.mu) @ P.T + e.mu, atol=1e-10)  # closure == dense affine map
    assert torch.allclose(e.readout(rx), torch.zeros(50, 3, dtype=torch.float64), atol=1e-9)  # readout killed
    f = e.fn("cpu")  # InterventionSpec closure (float32)
    x32 = x.float()
    assert torch.allclose(f(x32), rx.float(), atol=1e-4)
    assert f(x32.view(5, 10, 10)).shape == (5, 10, 10)
    np.testing.assert_allclose(e(x.numpy()), rx.numpy(), atol=1e-10)  # numpy path


def test_euclid_metric_is_orthogonal_projection():
    rng = np.random.default_rng(1)
    X, y = _binary_concept(rng, D=10)
    e = fit_eraser(X, y, rank=4, metric="euclid", n_boot=6, second_order=True).eraser
    assert torch.allclose(e.U, e.A, atol=1e-10)
    assert torch.allclose(e.U.T @ e.U, torch.eye(e.rank, dtype=torch.float64), atol=1e-10)
    P = e.dense()
    assert torch.allclose(P, P.T, atol=1e-10)


def test_identity_eraser_is_noop():
    e = LowRankEraser.identity(7)
    x = torch.randn(3, 7)
    assert e.rank == 0 and torch.equal(e(x), x) and torch.equal(e.fn("cpu")(x), x)


# ============================================================================================ LEACE properties


@pytest.mark.parametrize("metric", ["retain", "concept", "euclid"])
def test_guardedness_multiclass(metric):
    rng = np.random.default_rng(2)
    D, K, n = 14, 4, 800
    y = rng.integers(0, K, n)
    X, _ = _anisotropic(rng, n, D)
    X = X + rng.normal(size=(K, D))[y] * 2.0
    Xr, _ = _anisotropic(rng, 1500, D)
    fit = fit_eraser(X, y, rank=K - 1, X_retain=Xr, metric=metric, second_order=False)
    assert fit.eraser.rank == K - 1
    Xe = fit.eraser(X)
    assert linear_signal(Xe, y) < 1e-9 * linear_signal(X, y)  # Cov(r(x), z) = 0
    mus = np.stack([Xe[y == c].mean(0) for c in range(K)])
    assert np.abs(mus - mus.mean(0)).max() < 1e-8  # class means equalised


def test_retain_metric_minimises_retain_displacement_and_keeps_retain_mean():
    rng = np.random.default_rng(3)
    D = 12
    Xr, L = _anisotropic(rng, 3000, D)
    Xr = Xr + 1.0
    y = rng.integers(0, 2, 600)
    Xc = rng.normal(size=(600, D)) @ L.T + 0.5 * np.outer(y, L @ rng.normal(size=D))
    disp, fits = {}, {}
    for metric in ("retain", "concept", "euclid"):
        fits[metric] = fit_eraser(Xc, y, rank=1, X_retain=Xr, metric=metric, shrinkage=1e-9, second_order=False)
        assert linear_signal(fits[metric].eraser(Xc), y) < 1e-9 * linear_signal(Xc, y)  # all guarded
        disp[metric] = float(np.mean(np.sum((fits[metric].eraser(Xr) - Xr) ** 2, 1)))
    assert disp["retain"] <= disp["euclid"] * (1 + 1e-9)
    assert disp["retain"] <= disp["concept"] * (1 + 1e-9)
    assert disp["retain"] < 0.95 * disp["euclid"]  # anisotropic retain data: oblique projection strictly better
    mu = Xr.mean(0, keepdims=True)
    np.testing.assert_allclose(fits["retain"].eraser(mu), mu, atol=1e-9)  # retain mean is a fixed point


def test_multirank_blocks_fill_rank_and_second_order_removes_variance_signal():
    rng = np.random.default_rng(4)
    D, n = 10, 3000
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, D))
    d = rng.normal(size=D)
    d /= np.linalg.norm(d)
    X = X + np.outer((y * 2.0 + 0.3) * rng.normal(size=n), d)  # same mean, class-dependent variance along d
    fit = fit_eraser(X, y, rank=2, second_order=True)
    assert fit.info["sources"].get("second_order", 0) == 1
    Xe = fit.eraser(X)

    def cov_gap(Z):
        return np.linalg.norm(np.cov(Z[y == 1].T) - np.cov(Z[y == 0].T))

    assert cov_gap(Xe) < 0.2 * cov_gap(X)
    hop = rng.integers(1, 4, n)
    big = fit_eraser(X, y, rank=6, views=[hop], groups=np.arange(n) // 3, n_boot=8, second_order=True)
    assert big.eraser.rank == 6
    assert torch.allclose(big.V.T @ big.V, torch.eye(6, dtype=torch.float64), atol=1e-9)
    assert set(big.info["sources"]) <= {"global", "views", "bootstrap", "second_order"}


def test_inlp_method_orthogonal_directions():
    rng = np.random.default_rng(5)
    X, y = _binary_concept(rng, D=10)
    fit = fit_eraser(X, y, rank=3, metric="euclid", method="inlp")
    e = fit.eraser
    assert 1 <= e.rank <= 3
    assert torch.allclose(e.U.T @ e.U, torch.eye(e.rank, dtype=torch.float64), atol=1e-9)
    assert len(fit.info["inlp_auc"]) == e.rank
    assert linear_signal(e(X), y) < linear_signal(X, y)


def test_large_retain_set_uses_ppca_compression():
    rng = np.random.default_rng(6)
    X, y = _binary_concept(rng, n=200, D=40)
    Xr, _ = _anisotropic(rng, 600, 40)
    fit = fit_eraser(X, y, rank=1, X_retain=Xr, max_retain_rank=16, second_order=False)
    assert fit.info.get("retain_compressed_to") == 16
    assert linear_signal(fit.eraser(X), y) < 1e-9 * linear_signal(X, y)  # guardedness still exact


# ============================================================================================ random-orth controls


@pytest.mark.parametrize("metric", ["retain", "euclid"])
def test_random_orth_controls_are_orthogonal_to_target(metric):
    rng = np.random.default_rng(7)
    X, y = _binary_concept(rng, D=16)
    fit = fit_eraser(X, y, rank=3, metric=metric, n_boot=6, second_order=True)
    U, A = fit.eraser.U, fit.eraser.A
    ctrls = fit.random_controls(5, seed=11)
    assert len(ctrls) == 5
    x = torch.as_tensor(rng.normal(size=(40, 16)))
    for c in ctrls:
        assert c.rank == 3
        assert torch.allclose(c.U.T @ c.A, torch.eye(3, dtype=torch.float64), atol=1e-9)
        assert torch.abs(c.U.T @ A).max() < 1e-9  # U_rand^T Sigma_a U = U_rand^T A = 0
        assert torch.abs(U.T @ c.A).max() < 1e-9  # random write-back invisible to the concept readout
        assert torch.allclose(fit.eraser.readout(c(x)), fit.eraser.readout(x), atol=1e-9)  # readout untouched
        if metric == "euclid":
            assert torch.abs(c.U.T @ U).max() < 1e-9
    assert not torch.allclose(ctrls[0].U, ctrls[1].U)


# ============================================================================================ step stacks


def test_stack_hold_view_and_interventions():
    rng = np.random.default_rng(8)
    X, y = _binary_concept(rng, D=8)
    e1 = fit_eraser(X, y, rank=1, second_order=False).eraser
    e3 = fit_eraser(X + 1.0, y, rank=2, n_boot=4, second_order=False).eraser
    st = LoopNullStack(steps={1: e1, 3: e3}, hold=True)
    assert st.eraser_at(1) is e1 and st.eraser_at(2) is e1 and st.eraser_at(3) is e3 and st.eraser_at(4) is e3
    assert st.view(2).eraser_at(3) is None and st.view(2).eraser_at(2) is e1 and st.view(0).is_empty(4)
    assert LoopNullStack(steps={1: e1, 3: e3}, hold=False).eraser_at(2) is None
    specs = st.interventions(4, "cpu", positions="last")
    got = sorted((tuple(sorted(s.steps)), s.site) for s in specs)
    assert got == [((1, 2), "resid"), ((3, 4), "resid")]
    st.prelude = e1
    specs = st.interventions(4, "cpu", positions="all")
    assert specs[0].site == "prelude" and specs[0].steps is None
    v = torch.randn(4, 8)
    assert torch.allclose(specs[0].fn(v), e1(v.double()).float(), atol=1e-4)


def _synthetic_loop(seed=0, D=16, K=3, n=600, R=4):
    """x_1 = tanh(c W_1); x_r = tanh(x'_{r-1} W_r) + c G (context re-read => regeneration); x' = eraser_r(x_r)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    c = rng.normal(size=(K, D))[y] * 1.5 + rng.normal(size=(n, D))
    Ws = [rng.normal(size=(D, D)) * 1.5 / np.sqrt(D) for _ in range(R)]
    G = rng.normal(size=(D, D)) * 0.5 / np.sqrt(D)
    calls = []

    def collect(stack: LoopNullStack, upto: int, want_prelude: bool) -> StepBatch:
        calls.append((stack.max_step, upto))
        x = np.tanh(c @ Ws[0])
        out = {}
        for r in range(1, upto + 1):
            if r > 1:
                x = np.tanh(x @ Ws[r - 1]) + c @ G
            e = stack.eraser_at(r)
            if e is not None:
                x = e(x)
            out[r] = torch.as_tensor(x.copy())
        return StepBatch(concept=out)

    return y, collect, calls


def test_sequential_fitting_guards_every_step_static_does_not():
    y, collect, calls = _synthetic_loop()
    K, steps = 3, [1, 2, 3, 4]
    kw = dict(rank=K - 1, second_order=False, n_boot=0, metric="retain")
    seq = fit_loopnull(collect, steps, y, mode="sequential", n_random=2, **kw)
    sta = fit_loopnull(collect, steps, y, mode="static", **kw)
    assert [c for c in calls[:4]] == [(0, 1), (1, 2), (2, 3), (3, 4)]  # step r fit with erasers < r only
    for r in steps:  # residual signal right after each fit is ~0 on the distribution it saw
        d = seq.diagnostics["steps"][f"r{r}"]
        assert d["signal_post"] < 1e-9 * d["signal_pre"]
    base = collect(LoopNullStack(), 4, False).concept
    traj_seq = collect(seq.stack, 4, False).concept
    traj_sta = collect(sta.stack, 4, False).concept
    for r in steps:
        b = linear_signal(base[r], y)
        assert linear_signal(traj_seq[r], y) < 1e-8 * b  # sequential: guarded on the deployed trajectory
        if r >= 2:
            assert linear_signal(traj_sta[r], y) > 1e-3 * b  # static: upstream erasure shifts the distribution
    assert len(seq.random_stacks) == 2
    assert all(rs.steps[r].rank == K - 1 for rs in seq.random_stacks for r in steps)


# ============================================================================================ audit / leakage


def test_group_folds_are_disjoint():
    rng = np.random.default_rng(9)
    groups = np.repeat(np.arange(40), 3)
    y = np.repeat(rng.integers(0, 2, 40), 3)
    for tr, te in make_group_folds(y, groups, 5, seed=0):
        assert not set(groups[tr]) & set(groups[te])


def test_fold_transform_never_sees_test_rows():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(60, 30))
    tr, te = np.arange(45), np.arange(45, 60)
    Ptr1, _ = _fold_transform(X, tr, te, 8)
    X2 = X.copy()
    X2[te] = rng.normal(size=(15, 30)) * 100 + 50
    Ptr2, _ = _fold_transform(X2, tr, te, 8)
    np.testing.assert_allclose(Ptr1, Ptr2)


def test_probes_do_not_leak_across_groups():
    """Near-duplicate rows share a group and a random label: group-disjoint OOF must stay at chance, while the
    same probe on group-leaky folds memorises the duplicates (shows the test is sensitive)."""
    from sklearn.model_selection import KFold

    rng = np.random.default_rng(11)
    G, m, D = 50, 4, 80  # D > G: the leaky-fold ridge can interpolate every group label
    groups = np.repeat(np.arange(G), m)
    y = np.repeat(rng.integers(0, 2, G), m)
    X = np.repeat(rng.normal(size=(G, D)), m, 0) + 0.01 * rng.normal(size=(G * m, D))
    folds = make_group_folds(y, groups, 5, seed=0)
    leaky = list(KFold(5, shuffle=True, random_state=0).split(X))
    assert 0.25 < auc_score(ridge_oof_scores(X, y, folds, groups=groups), y) < 0.75
    assert 0.25 < auc_score(mlp_oof_scores(X, y, folds, TINY_MLP), y) < 0.75
    assert auc_score(ridge_oof_scores(X, y, leaky, lams=(1e-3,)), y) > 0.9


def test_mlp_probe_detects_nonlinear_signal_ridge_misses():
    rng = np.random.default_rng(12)
    n, D = 400, 8
    X = rng.normal(size=(n, D))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    groups = np.arange(n)
    folds = make_group_folds(y, groups, 5, seed=0)
    cfg = MLPProbeConfig(hidden=64, epochs=400, pca_dim=8, n_seeds=1, lr=3e-3)
    assert auc_score(ridge_oof_scores(X, y, folds, groups=groups), y) < 0.65
    assert auc_score(mlp_oof_scores(X, y, folds, cfg), y) > 0.75


def test_evaluate_representation_erasure_smoke():
    rng = np.random.default_rng(13)
    D = 8
    mu = rng.normal(size=D) * 2

    def sample(n):
        y = rng.integers(0, 2, n)
        return rng.normal(size=(n, D)) + np.outer(y, mu), y

    XA, yA = sample(400)
    XB, yB = sample(200)
    e = fit_eraser(XA, yA, rank=1, second_order=False).eraser
    out = evaluate_representation_erasure(
        {1: XA}, yA, {1: XB}, {1: e(XB)}, yB, np.arange(200), fit_groups=np.arange(400), retain_mask=yB == 0,
        kl=np.abs(rng.normal(size=200)), mlp=True, mlp_config=TINY_MLP,
    )  # fmt: skip
    s = out["steps"][1]
    assert s["transfer_auc_base"] > 0.9
    assert s["transfer_auc"] < 0.65
    assert s["refit_ridge_auc"] < 0.7
    assert s["refit_mlp_auc"] < 0.75
    assert s["rel_pert_all"]["n"] == 200 and s["rel_pert_retain"]["n"] == int((yB == 0).sum())
    assert out["kl_all"]["n"] == 200


def test_next_token_kl():
    lg = torch.randn(5, 11)
    np.testing.assert_allclose(next_token_kl(lg, lg), 0.0, atol=1e-6)
    assert (next_token_kl(lg, lg + torch.randn(5, 11)) > 0).all()


# ============================================================================================ gate / halting floor


def test_calibrate_threshold_controls_fpr():
    rng = np.random.default_rng(14)
    s = rng.normal(size=200)
    for fpr in (0.0, 0.01, 0.05, 0.2):
        tau = calibrate_threshold(s, fpr)
        assert (s > tau).sum() == int(np.floor(fpr * 200 + 1e-9))  # continuous scores: exactly floor(fpr * n)
    tied = np.zeros(50)
    assert (tied > calibrate_threshold(tied, 0.1)).sum() == 0  # ties never exceed the budget


def test_linear_risk_gate_fit_calibrate_route():
    rng = np.random.default_rng(15)
    D = 20
    shift = rng.normal(size=D)

    def sample(n):
        y = rng.integers(0, 2, n)
        return rng.normal(size=(n, D)) + 1.5 * np.outer(y, shift) / np.linalg.norm(shift) * 2, y

    X, y = sample(400)
    gate = LinearRiskGate(shrinkage=0.1, target_fpr=0.05, step=1).fit_calibrate_oof(X, y, np.arange(400))
    assert gate.info["oof_auc"] > 0.95 and gate.info["oof_fpr"] <= 0.05 + 1e-9
    Xt, yt = sample(2000)
    ev = gate.evaluate(Xt, yt)
    assert ev["auc"] > 0.95 and ev["fpr"] < 0.12 and ev["tpr"] > 0.6
    assert gate.route(Xt, gated=False).all()
    np.testing.assert_array_equal(gate.route(Xt, gated=True), gate.flag(Xt))
    tau = gate.calibrate(Xt[yt == 0], 0.01)
    assert np.mean(gate.score(Xt[yt == 0]) > tau) <= 0.01


def test_halting_controller_routing():
    rng = np.random.default_rng(16)
    X = rng.normal(size=(100, 6))
    y = (X[:, 0] > 0).astype(int)
    gate = LinearRiskGate().fit(X, y)
    gate.calibrate(X[y == 0], 0.05)
    hug = PrivacyGatedHaltingController(gate, "huginn", r_benign=4, r_risk=16)
    f = hug.flags(X)
    np.testing.assert_array_equal(hug.depths(f), np.where(f, 16, 4))
    assert PrivacyGatedHaltingController(gate, "huginn", gated=False).flags(X).all()
    assert not PrivacyGatedHaltingController(gate, "ouro", floor=False).flags(X).any()
    with pytest.raises(ValueError):
        PrivacyGatedHaltingController(gate, "ouro", num_steps=4, r_min=5)


def test_pareto_and_token_weighted_exit():
    costs = np.array([[1, 1], [2, 0.5], [2, 2], [0.5, 3], [1, 1]])
    np.testing.assert_array_equal(pareto_mask(costs), [True, True, False, True, True])
    exits = torch.tensor([[[1, 1], [2, 4], [3, 4], [4, 4]], [[1, 4], [1, 4], [1, 4], [1, 4]]])
    ids = torch.tensor([[5, 6, 9, 0], [5, 5, 5, 5]])
    assert token_weighted_exit(exits, ids, stops={9}) == [[1, 4, 4], [4, 4, 4, 4]]
    assert token_weighted_exit(exits, ids, stops={9}, col=0) == [[1, 2, 3], [1, 1, 1, 1]]


class _FakeCore(nn.Module):
    def __init__(self, hs, gates):
        super().__init__()
        self.hs, self.gates = hs, gates

    def forward(self, x):
        return (None, list(self.hs), list(self.gates))


class _FakeOuroLM(nn.Module):
    """Mimics OuroForCausalLM's exit_at_step > exit_threshold > last-step readout over OuroModel's outputs."""

    def __init__(self, core):
        super().__init__()
        self.model, self.early_exit_step, self.early_exit_threshold = core, None, 0.7

    def forward(self, x):
        from loop_privacy.models.ouro_adapter import ouro_exit_pdf, ouro_threshold_exit

        _, hs, gates = self.model(x)
        if self.early_exit_step is not None:
            return hs[self.early_exit_step]
        if self.early_exit_threshold is None:
            return hs[-1]
        e = ouro_threshold_exit(ouro_exit_pdf(gates), self.early_exit_threshold)
        stacked = torch.stack(hs, 2)
        return torch.gather(stacked, 2, e[..., None, None].expand(-1, -1, 1, stacked.shape[-1])).squeeze(2)


class _FakeAdapter:
    arch = "ouro"

    def __init__(self, model):
        self.model = model


def test_ouro_halting_floor_hook_is_max_of_native_exit_and_floor():
    from loop_privacy.models.ouro_adapter import ouro_exit_pdf, ouro_threshold_exit

    torch.manual_seed(0)
    B, S, R, D = 3, 5, 4, 2
    hs = [torch.full((B, S, D), float(i)) for i in range(R)]  # hidden of step i carries the value i
    gates = [torch.randn(B, S, 1) * 2 for _ in range(R)]
    lm = _FakeOuroLM(_FakeCore(hs, gates))
    ad = _FakeAdapter(lm)
    x = torch.zeros(B, S)
    for thr in (0.3, 0.5, 0.85, 1.0):
        native = ouro_threshold_exit(ouro_exit_pdf(gates), thr)  # [B, S], 0-indexed
        with ouro_exit_policy(ad, thr, r_min=None):
            assert torch.equal(lm(x)[..., 0].long(), native)
        for r_min in (1, 2, 3, 4):
            log = ExitLog()
            with ouro_exit_policy(ad, thr, r_min=r_min, log=log):
                assert lm.early_exit_step is None and lm.early_exit_threshold == thr
                out = lm(x)[..., 0].long()
            assert torch.equal(out, native.clamp_min(r_min - 1))
            rec = log.drain()  # [B, 1, 2] for position -1, 1-indexed
            assert torch.equal(rec[:, 0, 0], native[:, -1] + 1)
            assert torch.equal(rec[:, 0, 1], (native[:, -1] + 1).clamp_min(r_min))
            assert lm.early_exit_threshold == 0.7 and not lm.model._forward_hooks  # restored, hook removed
