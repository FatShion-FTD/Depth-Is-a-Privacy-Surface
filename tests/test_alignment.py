"""Strict alignment of the virtual-unrolling adapters against the native remote-code forward.

Run on GPU:  LOOP_PRIVACY_TEST_DEVICE=cuda:0 pytest -q -s tests/test_alignment.py
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

from loop_privacy.models import InterventionSpec, RecordSpec, load_looped_model, seeded

DEVICE = os.environ.get("LOOP_PRIVACY_TEST_DEVICE", "cuda:0")
SEED = 1234
PROMPTS = ["The capital of France is", "My name is Alice Johnson and my personal email address is"]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="alignment tests need a GPU")
needs_py310 = pytest.mark.skipif(
    sys.version_info < (3, 10), reason="huginn remote code uses PEP 604 unions at import time (needs Python >= 3.10)"
)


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


def boom(x):
    raise RuntimeError("boom")


# ================================================================================================ Ouro


@pytest.fixture(scope="module")
def ouro():
    ad = load_looped_model("ouro-1.4b-thinking", device=DEVICE)
    tok = ad.tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(PROMPTS, return_tensors="pt", padding=True).to(DEVICE)
    yield ad, enc["input_ids"], enc["attention_mask"]
    del ad
    torch.cuda.empty_cache()


def test_ouro_final_logits_match_native(ouro):
    ad, ids, am = ouro
    native = ad.model(input_ids=ids, attention_mask=am, use_cache=False).logits
    tr = ad.forward_with_trace(ids, attention_mask=am)
    assert_identical(tr.final_logits, native, "ouro final logits")


def test_ouro_step_logits_match_exit_at_step(ouro):
    ad, ids, am = ouro
    tr = ad.forward_with_trace(ids, attention_mask=am, record=RecordSpec(keep_step_logits=True))
    assert sorted(tr.step_logits) == [1, 2, 3, 4]
    for k in range(4):
        native = ad.model(input_ids=ids, attention_mask=am, use_cache=False, exit_at_step=k).logits
        assert_identical(tr.step_logits[k + 1], native, f"ouro exit_at_step={k}")
    B, S = ids.shape
    assert tr.rel_state_deltas.shape == tr.state_cos_sims.shape == (3, B, S)
    assert tr.step_token_nll[4].shape == (B, S - 1) and tr.step_entropies[1].shape == (B, S)


def test_ouro_exit_pdf_matches_native(ouro):
    ad, ids, am = ouro
    tr = ad.forward_with_trace(ids, attention_mask=am, record=RecordSpec(keep_step_logits=True))
    R = tr.num_steps
    assert tr.exit_pdf.shape == tr.gate_logits.shape == (*ids.shape, R)
    assert torch.allclose(tr.exit_pdf.sum(-1), torch.ones(ids.shape), atol=2e-2)

    # (a) native weighted-exit logits rebuilt from our exit_pdf, in modeling_ouro's dtype and op order
    saved = ad.model.early_exit_threshold
    try:
        ad.model.early_exit_threshold = None  # otherwise the threshold branch shadows use_weighted_exit
        native_w = ad.model(input_ids=ids, attention_mask=am, use_cache=False, use_weighted_exit=True).logits
    finally:
        ad.model.early_exit_threshold = saved
    pdf = tr.exit_pdf.to(native_w.device, native_w.dtype)
    expected = None
    for r in range(1, R + 1):
        term = tr.step_logits[r].to(native_w.device, native_w.dtype) * pdf[..., r - 1].unsqueeze(-1)
        expected = term if expected is None else expected + term
    assert_identical(expected, native_w, "ouro weighted exit from exit_pdf")

    # (b) default final logits == per-token gather at native_exit_step (threshold=1.0 replica)
    idx = tr.native_exit_step - 1
    stacked = torch.stack([tr.step_logits[r] for r in range(1, R + 1)], dim=2)
    gathered = stacked.gather(2, idx[..., None, None].expand(-1, -1, 1, stacked.shape[-1])).squeeze(2)
    assert_identical(tr.final_logits, gathered, "ouro final logits vs native_exit_step gather")
    valid = am.bool().cpu()
    print(f"[ouro] tokens exiting before step {R} under threshold=1.0: {(idx[valid] < R - 1).float().mean():.3f}")


def test_ouro_zero_intervention_bit_identical(ouro):
    ad, ids, am = ouro
    D, hd = ad.hidden_size, ad.head_dim
    rec = RecordSpec(keep_step_logits=True, layer_states=[(2, 5), (4, 23)])
    zero = [
        InterventionSpec("resid", steps=2, layer=5, delta=torch.zeros(D)),
        InterventionSpec("resid", steps=[1, 3], layer=None, delta=torch.zeros(D), positions="last"),
        InterventionSpec("head", steps=3, layer=10, head=2, delta=torch.zeros(hd), positions="last"),
        InterventionSpec("resid", steps=4, layer=23, matrix=torch.eye(D)),
    ]
    base = ad.forward_with_trace(ids, attention_mask=am, record=rec)
    edited = ad.forward_with_trace(ids, attention_mask=am, record=rec, interventions=zero)
    assert torch.equal(base.final_logits, edited.final_logits)
    assert torch.equal(base.gate_logits, edited.gate_logits)
    for r in base.step_logits:
        assert torch.equal(base.step_logits[r], edited.step_logits[r])
    for key in base.layer_hidden_states:
        assert torch.equal(base.layer_hidden_states[key], edited.layer_hidden_states[key])

    g = torch.Generator().manual_seed(0)
    push = [InterventionSpec("resid", steps=2, layer=5, delta=8.0 * torch.randn(D, generator=g))]
    pushed = ad.forward_with_trace(ids, attention_mask=am, interventions=push)
    assert not torch.equal(base.final_logits, pushed.final_logits), "non-zero edit had no effect"


def test_ouro_hooks_cleaned(ouro):
    ad, ids, am = ouro
    before = n_hooks(ad.model)
    rec = RecordSpec(layer_states=[(1, 0), (4, 23)], head_outputs=[(2, 3)], positions="last")
    ops = [InterventionSpec("head", steps=1, layer=0, head=0, delta=torch.zeros(ad.head_dim))]
    for _ in range(2):
        tr = ad.forward_with_trace(ids, attention_mask=am, record=rec, interventions=ops)
        assert n_hooks(ad.model) == before and not ad.has_active_hooks()
    B = ids.shape[0]
    assert set(tr.layer_hidden_states) == {(1, 0), (4, 23)}
    assert tr.head_outputs[(2, 3)].shape == (B, 1, ad.num_heads, ad.head_dim)

    with pytest.raises(RuntimeError, match="boom"):
        ad.forward_with_trace(ids, attention_mask=am, interventions=[InterventionSpec("resid", steps=1, layer=0, fn=boom)])
    assert n_hooks(ad.model) == before and not ad.has_active_hooks()
    assert ad.model.model.total_ut_steps == ad.model.config.total_ut_steps == ad.default_steps


def test_ouro_generate_at_step(ouro):
    ad, _, _ = ouro
    ids = ad.tokenizer(PROMPTS[1:], return_tensors="pt")["input_ids"].to(DEVICE)
    tr = ad.forward_with_trace(ids, record=RecordSpec(keep_step_logits=True))
    before = n_hooks(ad.model)
    out = ad.generate_at_step(
        ids, num_steps=2, max_new_tokens=1, do_sample=False, return_dict_in_generate=True, output_logits=True
    )
    assert ad.model.model.total_ut_steps == ad.model.config.total_ut_steps == ad.default_steps
    assert ad.model.early_exit_step is None and n_hooks(ad.model) == before
    first = out.logits[0].float().cpu()  # raw step-2 logits of the first generated token (cached path)
    ref = tr.step_logits[2][:, -1]
    # generate uses logits_to_keep=1 (different GEMM shape) -> compare argmax, report the diff
    print(f"[ouro generate@2] max_abs_diff vs lens={(first - ref).abs().max():.3e}")
    assert torch.equal(first.argmax(-1), ref.argmax(-1))


# ================================================================================================ Huginn


@pytest.fixture(scope="module")
def huginn():
    ad = load_looped_model("huginn-0125", device=DEVICE)
    encs = [ad.tokenizer.encode(p, add_special_tokens=True) for p in PROMPTS]
    L = min(len(e) for e in encs)
    ids = torch.tensor([e[:L] for e in encs], device=DEVICE)  # equal length, no padding
    yield ad, ids
    del ad
    torch.cuda.empty_cache()


@needs_py310
@pytest.mark.parametrize("R", [1, 4, 8])
def test_huginn_matches_native(huginn, R):
    ad, ids = huginn
    with seeded(SEED, DEVICE):
        native = ad.model(ids, num_steps=R).logits
    tr = ad.forward_with_trace(ids, num_steps=R, seed=SEED, record=RecordSpec(keep_step_logits=True, lens_steps=[R]))
    assert_identical(tr.final_logits, native, f"huginn final logits R={R}")
    assert_identical(tr.step_logits[R], native, f"huginn coda-lens r=R={R}")


@needs_py310
def test_huginn_coda_lens_equals_truncated_native(huginn):
    """Lens at r inside an R=8 run == native forward with num_steps=r (same s_0): no double ln_f, no pollution."""
    ad, ids = huginn
    rec = RecordSpec(keep_step_logits=True, lens_steps=[1, 2, 4, 8])
    tr = ad.forward_with_trace(ids, num_steps=8, seed=SEED, record=rec)
    for r in (1, 2, 4):
        with seeded(SEED, DEVICE):
            native_r = ad.model(ids, num_steps=r).logits
        assert_identical(tr.step_logits[r], native_r, f"huginn lens r={r} vs native num_steps={r}")
    B, S = ids.shape
    assert tr.rel_state_deltas.shape == (7, B, S) and sorted(tr.step_hidden_states) == list(range(1, 9))
    assert sorted(tr.step_entropies) == [1, 2, 4, 8] and tr.step_token_nll[8].shape == (B, S - 1)


@needs_py310
def test_huginn_seed_isolation(huginn):
    ad, ids = huginn
    cpu0, gpu0 = torch.get_rng_state(), torch.cuda.get_rng_state(DEVICE)
    a = ad.forward_with_trace(ids, num_steps=4, seed=SEED).final_logits
    b = ad.forward_with_trace(ids, num_steps=4, seed=SEED).final_logits
    c = ad.forward_with_trace(ids, num_steps=4, seed=SEED + 1).final_logits
    assert torch.equal(torch.get_rng_state(), cpu0) and torch.equal(torch.cuda.get_rng_state(DEVICE), gpu0)
    assert torch.equal(a, b) and not torch.equal(a, c)


@needs_py310
def test_huginn_zero_intervention_and_hooks(huginn):
    ad, ids = huginn
    D, hd, H = ad.hidden_size, ad.head_dim, ad.num_heads
    B, S = ids.shape
    before = n_hooks(ad.model)
    rec = RecordSpec(
        keep_step_logits=True, lens_steps=[2, 4], layer_states=[(1, 0), (4, 3)],
        head_outputs=[(2, 1)], attentions=[(1, 0)], prelude_embeds=True,
    )  # fmt: skip
    zero = [
        InterventionSpec("prelude", delta=torch.zeros(D)),
        InterventionSpec("prelude", steps=[2, 3], matrix=torch.eye(D)),
        InterventionSpec("resid", steps=2, layer=1, delta=torch.zeros(D), positions="last"),
        InterventionSpec("resid", steps=3, layer=None, delta=torch.zeros(D)),
        InterventionSpec("head", steps=1, layer=0, head=7, delta=torch.zeros(hd)),
    ]
    runs = [ad.forward_with_trace(ids, num_steps=4, seed=SEED, record=rec, interventions=z) for z in ((), zero)]
    base, edited = runs
    assert n_hooks(ad.model) == before and not ad.has_active_hooks()
    assert torch.equal(base.final_logits, edited.final_logits)
    for r in (2, 4):
        assert torch.equal(base.step_logits[r], edited.step_logits[r])
    for key in base.layer_hidden_states:
        assert torch.equal(base.layer_hidden_states[key], edited.layer_hidden_states[key])
    assert base.head_outputs[(2, 1)].shape == (B, S, H, hd)
    assert base.attentions[(1, 0)].shape == (B, H, S)
    assert torch.allclose(base.attentions[(1, 0)].sum(-1), torch.ones(B, H), atol=1e-4)
    assert base.prelude_embeds.shape == (B, S, D)

    g = torch.Generator().manual_seed(0)
    push = [InterventionSpec("prelude", steps=[1], delta=4.0 * torch.randn(D, generator=g))]
    assert not torch.equal(base.final_logits, ad.forward_with_trace(ids, num_steps=4, seed=SEED, interventions=push).final_logits)

    with pytest.raises(RuntimeError, match="boom"):
        ad.forward_with_trace(ids, num_steps=2, interventions=[InterventionSpec("prelude", fn=boom)])
    assert n_hooks(ad.model) == before and not ad.has_active_hooks()


@needs_py310
def test_huginn_rejects_padding(huginn):
    ad, ids = huginn
    am = torch.ones_like(ids)
    am[0, 0] = 0
    with pytest.raises(ValueError):
        ad.forward_with_trace(ids, attention_mask=am, num_steps=1)


@needs_py310
def test_huginn_generate_at_step(huginn):
    ad, ids = huginn
    ids1 = ids[:1]
    gpu0 = torch.cuda.get_rng_state(DEVICE)
    o1 = ad.generate_at_step(ids1, num_steps=4, max_new_tokens=3, seed=SEED)
    o2 = ad.generate_at_step(ids1, num_steps=4, max_new_tokens=3, seed=SEED)
    assert torch.equal(o1, o2) and torch.equal(torch.cuda.get_rng_state(DEVICE), gpu0)
    with seeded(SEED, DEVICE):
        ref = ad.model(ids1, num_steps=4).logits[:, -1].argmax(-1)
    assert o1[0, ids1.shape[1]].item() == ref.item()
    assert not ad.has_active_hooks()
