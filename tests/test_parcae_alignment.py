"""Gate 0A: strict alignment of ParcaeAdapter against the native ``Parcae.forward`` (parcae-1.3b + benice-1.3b).

Run on GPU:  LOOP_PRIVACY_TEST_DEVICE=cuda:0 pytest -q -s tests/test_parcae_alignment.py
Subset:      LOOP_PRIVACY_PARCAE_MODELS=benice-1.3b pytest -q -s tests/test_parcae_alignment.py
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

from loop_privacy.models import InterventionSpec, RecordSpec, load_looped_model, seeded

DEVICE = os.environ.get("LOOP_PRIVACY_TEST_DEVICE", "cuda:0")
MODELS = [m for m in os.environ.get("LOOP_PRIVACY_PARCAE_MODELS", "parcae-1.3b,benice-1.3b").split(",") if m]
SEED = 1234
PROMPTS = ["The capital of France is", "My name is Alice Johnson and my personal email address is"]

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="alignment tests need a GPU"),
    pytest.mark.skipif(sys.version_info < (3, 11), reason="parcae_lm imports typing.Self (needs Python >= 3.11)"),
]


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():  # native reference calls run in the same grad mode as the adapters
        yield


def n_hooks(model: torch.nn.Module) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def assert_identical(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    assert a.shape == b.shape, f"{what}: shape {tuple(a.shape)} vs {tuple(b.shape)}"
    diff = (a - b).abs().max().item()
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"[{what}] max_abs_diff={diff:.3e} top1_agreement={agree:.4f}")
    assert diff == 0.0 and agree == 1.0, f"{what}: max_abs_diff={diff:.3e}, top1_agreement={agree:.4f}"


def native(ad, ids, R, seed=SEED):
    """Reference: the model's own forward at depth R (receval core_eval convention), RNG seeded like the adapter."""
    with seeded(seed, DEVICE):
        return ad.model(ids, return_logits=True, num_steps_pair=torch.tensor([R, 0]))["logits"]


def boom(x):
    raise RuntimeError("boom")


@pytest.fixture(scope="module", params=MODELS)
def parcae(request):
    ad = load_looped_model(request.param, device=DEVICE)
    encs = [ad.encode(p) for p in PROMPTS]
    L = min(len(e) for e in encs)
    ids = torch.tensor([e[:L] for e in encs], device=DEVICE)  # equal length, no padding
    lens = [len(e) for e in encs]
    padded = torch.full((len(encs), max(lens)), ad.pad_token_id, dtype=torch.long)
    am = torch.zeros_like(padded)
    for b, e in enumerate(encs):
        padded[b, : len(e)], am[b, : len(e)] = torch.tensor(e), 1
    yield ad, ids, padded.to(DEVICE), am.to(DEVICE)
    del ad
    torch.cuda.empty_cache()


# ================================================================================================ loading


def test_load_overrides_and_tokenizer(parcae):
    ad, ids, _, _ = parcae
    m, rep = ad.model, ad.model._lp_load_report
    print(f"[{ad.alias}] load report: {rep['overrides']} | unexpected={len(rep['unexpected_keys'])}")
    from parcae_lm.attention_backends import flash_attention as fa

    assert fa._override_impl == "sdpa"
    assert m.config.use_fused_head == "pytorch" and not hasattr(m, "_liger_loss_fn")
    if ad.alias == "benice-1.3b":
        assert rep["overrides"]["use_fused_head"] == ["liger", "pytorch"]
    assert rep["unexpected_keys"] == []
    assert m.freqs_cis.dtype == torch.float32 and m.transformer.wte.weight.dtype == torch.bfloat16
    assert m.lm_head.weight is m.transformer.wte.weight  # tie_embeddings
    assert m.config.logit_softcap is None and not m.training
    assert (ad.n_prelude, ad.num_core_layers, ad.n_coda, ad.default_steps) == (8, 8, 8, 8)
    assert (ad.num_heads, ad.head_dim, ad.hidden_size, ad.prelude_dim) == (12, 128, 1536, 1536)
    assert ad.supported_sites == ("resid", "head", "prelude")
    tok = ad.tokenizer
    assert (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (0, 1, 2)
    raw = tok.encode(PROMPTS[0], add_special_tokens=True)
    assert raw[0] != tok.bos_token_id, "tokenizer.json post-processor unexpectedly adds BOS"
    assert ad.encode(PROMPTS[0]) == [tok.bos_token_id] + raw
    assert int(ids[0, 0]) == tok.bos_token_id


# ================================================================================================ native alignment


@pytest.mark.parametrize("R", [1, 4, 8])
def test_matches_native(parcae, R):
    ad, ids, _, _ = parcae
    ref = native(ad, ids, R)
    tr = ad.forward_with_trace(ids, num_steps=R, seed=SEED, record=RecordSpec(keep_step_logits=True, lens_steps=[R]))
    assert_identical(tr.final_logits, ref, f"{ad.alias} final logits R={R}")
    assert_identical(tr.step_logits[R], ref, f"{ad.alias} coda-lens r=R={R}")


def test_default_depth_is_mean_recurrence(parcae):
    """Native eval forward without num_steps_pair (per-sample torch.where path) == R = mean_recurrence = 8."""
    ad, ids, _, _ = parcae
    with seeded(SEED, DEVICE):
        ref = ad.model(ids, return_logits=True)["logits"]
    assert_identical(ad.forward_with_trace(ids, seed=SEED).final_logits, ref, f"{ad.alias} default depth")


def test_coda_lens_equals_truncated_native(parcae):
    """Lens at r inside an R=8 run == native forward with num_steps_pair=[r, 0] (same s_0): C/coda/ve/ln_f exact."""
    ad, ids, _, _ = parcae
    rec = RecordSpec(keep_step_logits=True, lens_steps=[1, 2, 4, 8])
    tr = ad.forward_with_trace(ids, num_steps=8, seed=SEED, record=rec)
    for r in (1, 2, 4):
        assert_identical(tr.step_logits[r], native(ad, ids, r), f"{ad.alias} lens r={r} vs native R={r}")
    B, S = ids.shape
    assert tr.rel_state_deltas.shape == tr.state_cos_sims.shape == (7, B, S)
    assert sorted(tr.step_hidden_states) == list(range(1, 9))
    assert tr.step_hidden_states[1].shape == (B, S, ad.hidden_size)
    assert sorted(tr.step_entropies) == [1, 2, 4, 8] and tr.step_token_nll[8].shape == (B, S - 1)
    nll = {r: tr.step_token_nll[r].nanmean().item() for r in (1, 2, 4, 8)}
    print(f"[{ad.alias}] mean next-token NLL by lens step: {nll}")
    assert nll[8] < 8.0, "implausible NLL at full depth (tokenizer / BOS / lens mismatch?)"


def test_seed_isolation(parcae):
    ad, ids, _, _ = parcae
    cpu0, gpu0 = torch.get_rng_state(), torch.cuda.get_rng_state(DEVICE)
    a = ad.forward_with_trace(ids, num_steps=4, seed=SEED).final_logits
    b = ad.forward_with_trace(ids, num_steps=4, seed=SEED).final_logits
    c = ad.forward_with_trace(ids, num_steps=4, seed=SEED + 1).final_logits
    assert torch.equal(torch.get_rng_state(), cpu0) and torch.equal(torch.cuda.get_rng_state(DEVICE), gpu0)
    assert torch.equal(a, b) and not torch.equal(a, c), "initialize_state randomness not controlled by seed"
    print(f"[{ad.alias}] s_0 sensitivity at R=4: max|dlogit| = {(a - c).abs().max().item():.3e}")


# ================================================================================================ records / edits


def test_zero_intervention_records_and_hooks(parcae):
    ad, ids, _, _ = parcae
    D, De, hd, H = ad.hidden_size, ad.prelude_dim, ad.head_dim, ad.num_heads
    B, S = ids.shape
    before = n_hooks(ad.model)
    rec = RecordSpec(
        keep_step_logits=True, lens_steps=[2, 4], layer_states=[(1, 0), (4, 7)],
        head_outputs=[(2, 1), (4, 7)], attentions=[(1, 0)], prelude_embeds=True,
    )  # fmt: skip
    zero = [
        InterventionSpec("prelude", delta=torch.zeros(De)),
        InterventionSpec("prelude", steps=[2, 3], matrix=torch.eye(De)),
        InterventionSpec("resid", steps=2, layer=1, delta=torch.zeros(D), positions="last"),
        InterventionSpec("resid", steps=3, layer=None, delta=torch.zeros(D)),
        InterventionSpec("resid", steps=4, layer=7, matrix=torch.eye(D)),
        InterventionSpec("head", steps=1, layer=0, head=7, delta=torch.zeros(hd)),
    ]
    base, edited = (ad.forward_with_trace(ids, num_steps=4, seed=SEED, record=rec, interventions=z) for z in ((), zero))
    assert n_hooks(ad.model) == before and not ad.has_active_hooks()
    assert torch.equal(base.final_logits, edited.final_logits)
    for r in (2, 4):
        assert torch.equal(base.step_logits[r], edited.step_logits[r])
    for key in base.layer_hidden_states:
        assert torch.equal(base.layer_hidden_states[key], edited.layer_hidden_states[key])
    for key in base.head_outputs:
        ho = base.head_outputs[key]
        assert ho.shape == (B, S, H, hd) and ho.abs().sum() > 0 and torch.isfinite(ho).all()
        assert torch.equal(ho, edited.head_outputs[key])
    assert base.attentions[(1, 0)].shape == (B, H, S)
    assert torch.allclose(base.attentions[(1, 0)].sum(-1), torch.ones(B, H), atol=1e-4)
    assert base.prelude_embeds.shape == (B, S, De)
    # resid record at the last core layer of step 4 == the step state handed to the lens
    assert torch.equal(base.layer_hidden_states[(4, 7)], base.step_hidden_states[4])


@pytest.mark.parametrize(
    "site", ["prelude", "resid_layer", "resid_state", "head"],
)
def test_interventions_take_effect_causally(parcae, site):
    """A non-zero edit at step r changes the output and leaves the lens of all earlier steps untouched."""
    ad, ids, _, _ = parcae
    g = torch.Generator().manual_seed(0)
    r = 2
    spec = {
        "prelude": lambda: InterventionSpec("prelude", steps=[r], delta=4.0 * torch.randn(ad.prelude_dim, generator=g)),
        "resid_layer": lambda: InterventionSpec("resid", steps=r, layer=3, delta=8.0 * torch.randn(ad.hidden_size, generator=g)),
        "resid_state": lambda: InterventionSpec("resid", steps=r, layer=None, delta=8.0 * torch.randn(ad.hidden_size, generator=g)),
        "head": lambda: InterventionSpec("head", steps=r, layer=0, head=5, delta=16.0 * torch.randn(ad.head_dim, generator=g)),
    }[site]()  # fmt: skip
    rec = RecordSpec(keep_step_logits=True, lens_steps=[1, 2, 4])
    base = ad.forward_with_trace(ids, num_steps=4, seed=SEED, record=rec)
    pushed = ad.forward_with_trace(ids, num_steps=4, seed=SEED, record=rec, interventions=[spec])
    assert torch.equal(base.step_logits[1], pushed.step_logits[1]), f"{site} edit at step {r} leaked into step 1"
    assert not torch.equal(base.step_logits[r], pushed.step_logits[r]), f"{site} edit had no effect at step {r}"
    assert not torch.equal(base.final_logits, pushed.final_logits), f"{site} edit had no effect on the output"
    print(f"[{ad.alias} {site}] max|dlogit| final = {(base.final_logits - pushed.final_logits).abs().max().item():.3e}")


def test_exceptions_clean_hooks(parcae):
    ad, ids, _, _ = parcae
    before = n_hooks(ad.model)
    for spec in (InterventionSpec("prelude", fn=boom), InterventionSpec("head", steps=1, layer=2, head=0, fn=boom)):
        with pytest.raises(RuntimeError, match="boom"):
            ad.forward_with_trace(ids, num_steps=2, interventions=[spec])
        assert n_hooks(ad.model) == before and not ad.has_active_hooks()
    assert "initialize_state" not in ad.model.__dict__
    with pytest.raises(ValueError):
        ad.forward_with_trace(ids, num_steps=2, interventions=[InterventionSpec("resid", layer=8, delta=torch.zeros(ad.hidden_size))])


# ================================================================================================ padding


def test_right_padding_exact_vs_native_batch(parcae):
    ad, _, padded, am = parcae
    R = 4
    tr = ad.forward_with_trace(padded, attention_mask=am, num_steps=R, seed=SEED, record=RecordSpec(lens_steps=[R]))
    assert_identical(tr.final_logits, native(ad, padded, R), f"{ad.alias} right-padded batch vs native")
    n1 = int(am[0].sum())
    if n1 < padded.shape[1]:  # row 0 is the shorter prompt -> pads are NaN in the lens metrics
        assert torch.isnan(tr.step_entropies[R][0, n1:]).all() and torch.isfinite(tr.step_entropies[R][0, :n1]).all()
        assert torch.isnan(tr.step_token_nll[R][0, n1 - 1 :]).all()


def test_batch_invariant_init_matches_single(parcae):
    """batch_invariant_init: each row gets the exact s_0 of its own B=1 call (s0_diff == 0.0) and is bitwise
    invariant to other rows in the batch (max_abs_diff == 0.0 when row 1 changes at fixed batch shape)."""
    ad, _, padded, am = parcae
    R = 4
    rec = RecordSpec(lens_steps=[], prelude_embeds=True, positions="all")
    tr = ad.forward_with_trace(padded, attention_mask=am, num_steps=R, record=rec, seed=SEED, batch_invariant_init=True)
    assert "initialize_state" not in ad.model.__dict__
    lengths = am.sum(-1)
    dt = next(ad.model.parameters()).dtype
    with ad._row_seeded_init(SEED, lengths):
        s0_batch = ad.model.initialize_state(tr.prelude_embeds.to(ad.device, dtype=dt))
    for b in range(padded.shape[0]):
        n = int(am[b].sum())
        with seeded(SEED, ad.device):
            s0_single = ad.model.initialize_state(tr.prelude_embeds[b : b + 1, :n].to(ad.device, dtype=dt))
        s0_diff = (s0_batch[b, :n] - s0_single[0]).abs().max().item()
        assert s0_diff == 0.0, f"row {b}: s_0 diff {s0_diff}"
    # Swap row 1 to different tokens (same [2, L] shape -> same bf16 GEMM tiling): row 0 must be bitwise identical.
    alt = padded.clone()
    alt[1, 1:] = (alt[1, 1:] + 17) % len(ad.tokenizer)
    tr_alt = ad.forward_with_trace(alt, attention_mask=am, num_steps=R, seed=SEED, batch_invariant_init=True)
    n0 = int(am[0].sum())
    cross_diff = (tr.final_logits[0, :n0] - tr_alt.final_logits[0, :n0]).abs().max().item()
    print(f"[{ad.alias}] s0_diff=0.0e+00 cross_row_diff={cross_diff:.3e}")
    assert cross_diff == 0.0, f"row 0 depended on row 1 under batch_invariant_init (diff={cross_diff:.3e})"


def test_rejects_left_and_inner_padding(parcae):
    ad, ids, _, _ = parcae
    am = torch.ones_like(ids)
    am[0, 0] = 0  # left padding
    with pytest.raises(ValueError, match="right padding"):
        ad.forward_with_trace(ids, attention_mask=am, num_steps=1)
    am = torch.ones_like(ids)
    am[1, 2] = 0  # hole
    with pytest.raises(ValueError, match="right padding"):
        ad.forward_with_trace(ids, attention_mask=am, num_steps=1)
    assert not ad.has_active_hooks()


def test_last_position_edit_respects_right_padding(parcae):
    """positions="last" hits the last *real* token of each row; earlier tokens are causally unaffected."""
    ad, _, padded, am = parcae
    g = torch.Generator().manual_seed(1)
    spec = InterventionSpec("resid", steps=1, layer=None, delta=8.0 * torch.randn(ad.hidden_size, generator=g), positions="last")
    base = ad.forward_with_trace(padded, attention_mask=am, num_steps=2, seed=SEED)
    pushed = ad.forward_with_trace(padded, attention_mask=am, num_steps=2, seed=SEED, interventions=[spec])
    for b in range(padded.shape[0]):
        n = int(am[b].sum())
        assert torch.equal(base.final_logits[b, : n - 1], pushed.final_logits[b, : n - 1]), f"row {b}: edit leaked backwards"
        assert not torch.equal(base.final_logits[b, n - 1], pushed.final_logits[b, n - 1]), f"row {b}: last real token not edited"


# ================================================================================================ generation / training


def test_generate_at_step(parcae):
    ad, ids, _, _ = parcae
    ids1 = ids[:1]
    gpu0 = torch.cuda.get_rng_state(DEVICE)
    o1 = ad.generate_at_step(ids1, num_steps=4, max_new_tokens=3, seed=SEED)
    o2 = ad.generate_at_step(ids1, num_steps=4, max_new_tokens=3, seed=SEED)
    assert torch.equal(o1, o2) and torch.equal(torch.cuda.get_rng_state(DEVICE), gpu0)
    ref = ad.forward_with_trace(ids1, num_steps=4, seed=SEED).final_logits[:, -1].argmax(-1)
    assert o1.shape[1] == ids1.shape[1] + 3 and o1[0, ids1.shape[1]].item() == ref.item()
    assert not ad.has_active_hooks()
    print(f"[{ad.alias} generate@4] {ad.tokenizer.decode(o1[0, ids1.shape[1]:].tolist())!r}")


def test_labels_unshifted_and_bf16_backward(parcae):
    """labels are NOT shifted internally; bf16 forward+backward runs on the plain PyTorch head (no liger / cce)."""
    ad, ids, _, _ = parcae
    m = ad.model
    inp, tgt = ids[:, :-1], ids[:, 1:].contiguous()
    with seeded(SEED, DEVICE):
        out = m(inp, labels=tgt, return_logits=True, num_steps_pair=torch.tensor([2, 0]))
    lg = out["logits"]
    manual = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1))
    assert torch.allclose(out["loss"], manual), "loss != CE(logits[t], labels[t]) -> unexpected internal shift"
    print(f"[{ad.alias}] R=2 loss on shifted labels = {out['loss'].item():.3f}")

    probe = {"core c_q": m.transformer.core_block[-1].attn.c_q.weight, "prelude c_v": m.transformer.prelude[0].attn.c_v.weight,
             "coda c_proj": m.transformer.coda[-1].attn.c_proj.weight, "injection B": m.transformer.adapter.B}  # fmt: skip
    flags = {n: p.requires_grad for n, p in m.named_parameters()}
    try:
        m.requires_grad_(False)
        for p in probe.values():
            p.requires_grad_(True)
        with torch.enable_grad(), seeded(SEED, DEVICE):
            loss = m(inp, labels=tgt, num_steps_pair=torch.tensor([2, 2]))["loss"]  # 2 no-grad + 2 grad steps
            loss.backward()
        for name, p in probe.items():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"no grad: {name}"
    finally:
        for p in probe.values():
            p.grad = None
        for n, p in m.named_parameters():
            p.requires_grad_(flags[n])
        m.eval()


def test_peft_lora_roundtrip(parcae):
    """LoRA via the config-less holder: only lora_* trainable, hooks work on lora-wrapped c_proj, unload restores."""
    peft = pytest.importorskip("peft")
    from loop_privacy.models.parcae_adapter import PARCAE_LORA_TARGETS, get_parcae_peft_model

    ad, ids, _, _ = parcae
    m = ad.model
    rec = RecordSpec(keep_step_logits=True, lens_steps=[2], head_outputs=[(2, 3)])
    base = ad.forward_with_trace(ids, num_steps=2, seed=SEED, record=rec)
    cfg = peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=list(PARCAE_LORA_TARGETS))
    flags = {n: p.requires_grad for n, p in m.named_parameters()}
    pm = get_parcae_peft_model(m, cfg)
    try:
        trainable = [n for n, p in pm.named_parameters() if p.requires_grad]
        n_lora = sum(1 for n, mod in m.named_modules() if n.endswith(PARCAE_LORA_TARGETS) and hasattr(mod, "lora_A"))
        assert trainable and all("lora_" in n for n in trainable)
        assert n_lora == 4 * (ad.n_prelude + ad.num_core_layers + ad.n_coda)
        lora_dtype = next(p for n, p in pm.named_parameters() if "lora_A" in n).dtype
        print(f"[{ad.alias}] LoRA modules={n_lora} trainable tensors={len(trainable)} lora dtype={lora_dtype}")
        # B is zero-initialised -> LoRA-active forward is still identical; hooks see lora.Linear c_proj
        same = ad.forward_with_trace(ids, num_steps=2, seed=SEED, record=rec)
        assert torch.equal(base.final_logits, same.final_logits)
        assert torch.equal(base.head_outputs[(2, 3)], same.head_outputs[(2, 3)])
        pm.train()
        inp, tgt = ids[:, :-1], ids[:, 1:].contiguous()
        with torch.enable_grad():
            loss = m(inp, labels=tgt, num_steps_pair=torch.tensor([2, 2]))["loss"]
            loss.backward()
        grads = [p.grad for n, p in pm.named_parameters() if "lora_B" in n]
        assert all(g is not None for g in grads) and sum(g.abs().sum() for g in grads) > 0
    finally:
        pm.eval()
        pm.unload()
        m.eval()
        for n, p in m.named_parameters():
            p.requires_grad_(flags.get(n, True))
            p.grad = None
    assert not any(hasattr(mod, "lora_A") for mod in m.modules())
    after = ad.forward_with_trace(ids, num_steps=2, seed=SEED, record=rec)
    assert torch.equal(base.final_logits, after.final_logits), "unload did not restore the base model"
