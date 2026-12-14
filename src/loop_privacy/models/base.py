"""Unified virtual-unrolling interface for looped (recurrent-depth) LMs.

Conventions
-----------
* Loop step ``r`` is 1-indexed (``r = 1..R``); core layer ``l`` is 0-indexed inside the shared block.
* "Step state" = the tensor handed from loop r to loop r+1 and read by the output lens:
  Ouro -> post-``model.norm`` hidden (== native ``hidden_states_list[r-1]``);
  Huginn -> raw core-block output (pre-``ln_f``, i.e. what ``adapter`` consumes next step).
* Adapters run the *native* remote-code forward; tracing/editing is done exclusively with hooks that
  live inside ``LoopedModelAdapter._session`` and are removed in ``finally`` (also on exceptions).
* Edits are computed in float32 and cast back to the activation dtype, so a zero ``delta`` or an
  identity ``matrix`` is bit-identical to no intervention.
"""

from __future__ import annotations

import abc
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

Positions = Union[str, Sequence[int]]  # "all" | "last" | explicit token indices
LayerSel = Union[None, str, Iterable[Tuple[int, int]]]  # None | "all" | {(r, l), ...}
SITES = ("resid", "head", "prelude")


def _as_steps(steps) -> Optional[FrozenSet[int]]:
    if steps is None:
        return None
    if isinstance(steps, int):
        return frozenset({steps})
    return frozenset(int(s) for s in steps)


def _as_sel(sel: LayerSel):
    if sel is None or sel == "all":
        return sel
    if isinstance(sel, str):
        raise ValueError(f"layer selection must be None, 'all' or (r, l) pairs, got {sel!r}")
    return frozenset((int(r), int(l)) for r, l in sel)


@dataclass
class InterventionSpec:
    """One activation edit, applied at every loop step in ``steps`` (None = all steps).

    site="resid":   residual stream output of core layer ``layer``; ``layer=None`` edits the loop-step
                    output state (Ouro: after ``model.norm``; Huginn: same as the last core layer).
    site="head":    per-head input of the attention output projection (Ouro ``o_proj``, Huginn ``proj``).
    site="prelude": Huginn only; the prelude embedding ``e`` concatenated into ``adapter`` at ``steps``.

    Each selected vector v is replaced by ``fn(v @ matrix.T + scale * delta)`` (terms optional, float32).
    ``positions``: "all", "last" (last non-pad token if an attention mask is given), or token indices.
    """

    site: str
    steps: Any = None
    layer: Optional[int] = None
    head: Optional[int] = None
    delta: Optional[Tensor] = None
    matrix: Optional[Tensor] = None
    fn: Optional[Callable[[Tensor], Tensor]] = None
    scale: float = 1.0
    positions: Positions = "all"

    def __post_init__(self):
        if self.site not in SITES:
            raise ValueError(f"site must be one of {SITES}, got {self.site!r}")
        self.steps = _as_steps(self.steps)
        if self.site == "head" and (self.layer is None or self.head is None):
            raise ValueError("site='head' needs both layer and head")
        if self.site == "resid" and self.head is not None:
            raise ValueError("site='resid' does not take a head index")
        if self.site == "prelude" and (self.layer is not None or self.head is not None):
            raise ValueError("site='prelude' takes neither layer nor head")
        if self.delta is None and self.matrix is None and self.fn is None:
            raise ValueError("an intervention needs at least one of delta / matrix / fn")
        if isinstance(self.positions, str) and self.positions not in ("all", "last"):
            raise ValueError(f"positions must be 'all', 'last' or indices, got {self.positions!r}")

    def matches(self, site: str, r: int, layer: Optional[int]) -> bool:
        return self.site == site and (self.steps is None or r in self.steps) and self.layer == layer


@dataclass
class RecordSpec:
    """What ``forward_with_trace`` stores (per-token lens metrics are always computed for ``lens_steps``)."""

    lens_steps: Optional[Sequence[int]] = None  # None -> every loop step
    keep_step_logits: bool = False  # full [B, S, V] lens logits per step (large for Huginn)
    step_states: bool = True
    layer_states: LayerSel = None
    head_outputs: LayerSel = None
    attentions: LayerSel = None
    attn_rows: str = "last"  # "last" -> [B, H, K]; "all" -> [B, H, S, K]
    prelude_embeds: bool = False
    positions: str = "all"  # token positions kept for step/layer/head records ("last" keeps S'=1)
    offload: bool = True  # True: float32 on CPU; False: keep device + native dtype

    def __post_init__(self):
        for name in ("layer_states", "head_outputs", "attentions"):
            setattr(self, name, _as_sel(getattr(self, name)))
        if self.positions not in ("all", "last") or self.attn_rows not in ("all", "last"):
            raise ValueError("positions / attn_rows must be 'all' or 'last'")

    def wants(self, what: str, r: int, l: int) -> bool:
        sel = getattr(self, what)
        return sel == "all" or (sel is not None and (r, l) in sel)

    def wants_layer(self, what: str, l: int) -> bool:
        sel = getattr(self, what)
        return sel == "all" or (sel is not None and any(ll == l for _, ll in sel))


@dataclass
class TraceResult:
    final_logits: Tensor  # native forward logits, untouched (device + native dtype)
    num_steps: int
    step_hidden_states: Dict[int, Tensor] = field(default_factory=dict)  # r -> [B, S, D]
    step_logits: Dict[int, Tensor] = field(default_factory=dict)  # r -> [B, S, V]
    step_entropies: Dict[int, Tensor] = field(default_factory=dict)  # r -> [B, S]
    step_token_nll: Dict[int, Tensor] = field(default_factory=dict)  # r -> [B, S-1], target = input_ids[:, 1:]
    rel_state_deltas: Optional[Tensor] = None  # [R-1, B, S]  ||h_r - h_{r-1}|| / ||h_{r-1}||, r = 2..R
    state_cos_sims: Optional[Tensor] = None  # [R-1, B, S]  cos(h_r, h_{r-1})
    gate_logits: Optional[Tensor] = None  # [B, S, R]  Ouro early-exit gate logits
    exit_pdf: Optional[Tensor] = None  # [B, S, R]  Ouro Ponder-Gate exit distribution
    expected_exit_step: Optional[Tensor] = None  # [B, S]  sum_r r * p_r (1-indexed)
    native_exit_step: Optional[Tensor] = None  # [B, S]  Ouro: step whose logits native forward returned
    layer_hidden_states: Optional[Dict[Tuple[int, int], Tensor]] = None  # (r, l) -> [B, S, D]
    head_outputs: Optional[Dict[Tuple[int, int], Tensor]] = None  # (r, l) -> [B, S, H, head_dim]
    attentions: Optional[Dict[Tuple[int, int], Tensor]] = None  # (r, l) -> [B, H, (S,) K]
    prelude_embeds: Optional[Tensor] = None  # Huginn prelude output e: [B, S, D]
    attention_mask: Optional[Tensor] = None
    lens_steps: Tuple[int, ...] = ()


# --------------------------------------------------------------------------------------------- helpers


def patch_mutable_kv_attrs(cls) -> bool:
    """Allow custom HF Cache subclasses to assign self.key_cache / self.value_cache under transformers>=4.54."""
    patched = False
    for attr in ("key_cache", "value_cache"):
        prop = getattr(cls, attr, None)
        if isinstance(prop, property) and prop.fset is None:
            backing = f"_lp_{attr}"
            setattr(
                cls,
                attr,
                property(
                    lambda self, b=backing: getattr(self, b),
                    lambda self, val, b=backing: setattr(self, b, val),
                ),
            )
            patched = True
    return patched


@contextmanager
def seeded(seed: Optional[int], device):
    """Seed CPU + ``device`` RNGs locally; the caller's RNG state is restored on exit."""
    if seed is None:
        yield
        return
    device = torch.device(device)
    cuda = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.default_generator.manual_seed(seed)
        if cuda:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


def last_index(attention_mask: Optional[Tensor]) -> Optional[Tensor]:
    """Index of the last attended token per row (works for left and right padding)."""
    if attention_mask is None:
        return None
    am = attention_mask.bool()
    return am.shape[1] - 1 - am.flip(-1).int().argmax(-1)


def select_last(t: Tensor, last_idx: Optional[Tensor]) -> Tensor:
    if last_idx is None:
        return t[:, -1]
    return t[torch.arange(t.shape[0], device=t.device), last_idx.to(t.device)]


def apply_at_positions(t: Tensor, positions: Positions, last_idx: Optional[Tensor], fn) -> Tensor:
    """Apply ``fn`` (vector-wise on the last dim) to the selected token positions of ``t`` [B, S, ...]."""
    if positions == "all":
        return fn(t)
    out = t.clone()
    if positions == "last":
        rows = torch.arange(t.shape[0], device=t.device)
        cols = (
            torch.full_like(rows, t.shape[1] - 1) if last_idx is None else last_idx.to(t.device)
        )
        out[rows, cols] = fn(t[rows, cols])
    else:
        cols = torch.as_tensor(list(positions), device=t.device, dtype=torch.long)
        out[:, cols] = fn(t[:, cols])
    return out


def token_entropy(logits: Tensor) -> Tensor:
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(-1)


def token_nll(logits: Tensor, input_ids: Tensor) -> Tensor:
    B, S = input_ids.shape
    lg = logits[:, :-1].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), input_ids[:, 1:].reshape(-1), reduction="none")
    return nll.view(B, S - 1)


def mask_pad(t: Tensor, attention_mask: Optional[Tensor], shift: bool = False) -> Tensor:
    """NaN-out padded positions of a [..., B, S] (or [..., B, S-1] if ``shift``) metric."""
    if attention_mask is None:
        return t
    am = attention_mask.bool().to(t.device)
    if shift:
        am = am[:, 1:] & am[:, :-1]
    return t.masked_fill(~am, float("nan"))


def store(t: Tensor, record: RecordSpec, last_idx: Optional[Tensor] = None, positions: bool = True) -> Tensor:
    t = t.detach()
    if positions and record.positions == "last":
        t = select_last(t, last_idx).unsqueeze(1)
    return t.float().cpu() if record.offload else t


def select_rows(w: Tensor, rows: str, last_idx: Optional[Tensor]) -> Tensor:
    """Attention probs [B, H, S, K] -> [B, H, K] for the last query row, or unchanged for 'all'."""
    if rows == "all":
        return w
    return select_last(w.transpose(1, 2), last_idx)


class _PreparedOp:
    """An InterventionSpec with tensors moved to the model device once."""

    def __init__(self, spec: InterventionSpec, device: torch.device):
        self.spec = spec
        f32 = dict(device=device, dtype=torch.float32)
        self.delta = None if spec.delta is None else spec.scale * spec.delta.detach().to(**f32)
        self.matrix = None if spec.matrix is None else spec.matrix.detach().to(**f32)

    def _edit(self, v: Tensor) -> Tensor:
        x = v.float()
        if self.matrix is not None:
            x = x @ self.matrix.T
        if self.delta is not None:
            x = x + self.delta
        if self.spec.fn is not None:
            x = self.spec.fn(x)
        return x.to(v.dtype)

    def apply(self, t: Tensor, last_idx: Optional[Tensor]) -> Tensor:
        return apply_at_positions(t, self.spec.positions, last_idx, self._edit)


@dataclass
class _Session:
    """Per-forward hook state; discarded (set to None) when the session closes."""

    record: Optional[RecordSpec]
    ops: List[_PreparedOp]
    last_idx: Optional[Tensor]
    extra: Dict[str, Any]
    r: int = 0  # current loop step (1-indexed)
    l: int = -1  # current core layer
    steps_done: int = 0  # completed loop steps in the current forward (Huginn adapter-step indexing)
    freqs_cis: Optional[Tensor] = None
    layer_states: Dict[Tuple[int, int], Tensor] = field(default_factory=dict)
    head_outputs: Dict[Tuple[int, int], Tensor] = field(default_factory=dict)
    attentions: Dict[Tuple[int, int], Tensor] = field(default_factory=dict)

    def select(self, site: str, r: int, layer: Optional[int] = None) -> List[_PreparedOp]:
        return [op for op in self.ops if op.spec.matches(site, r, layer)]

    def has(self, site: str, layer: Any = ...) -> bool:
        return any(op.spec.site == site and (layer is ... or op.spec.layer == layer) for op in self.ops)

    def wants(self, what: str, r: int, l: int) -> bool:
        return self.record is not None and self.record.wants(what, r, l)

    def wants_layer(self, what: str, l: int) -> bool:
        return self.record is not None and self.record.wants_layer(what, l)

    def keep(self, t: Tensor) -> Tensor:
        return store(t, self.record, self.last_idx)

    def keep_attn(self, w: Tensor) -> Tensor:
        return store(select_rows(w, self.record.attn_rows, self.last_idx), self.record, positions=False)

    def fill(self, res: TraceResult) -> None:
        rec = self.record
        res.layer_hidden_states = self.layer_states if rec.layer_states is not None else None
        res.head_outputs = self.head_outputs if rec.head_outputs is not None else None
        res.attentions = self.attentions if rec.attentions is not None else None


class StepAccumulator:
    """Per-loop-step statistics: state deltas / cosines, lens logits, entropies, next-token NLL."""

    def __init__(self, record: RecordSpec, input_ids: Tensor, attention_mask: Optional[Tensor], num_steps: int):
        lens = range(1, num_steps + 1) if record.lens_steps is None else [int(r) for r in record.lens_steps]
        bad = [r for r in lens if not 1 <= r <= num_steps]
        if bad:
            raise ValueError(f"lens_steps {bad} outside 1..{num_steps}")
        self.record, self.input_ids, self.mask = record, input_ids, attention_mask
        self.last_idx = last_index(attention_mask)
        self.lens_steps = tuple(sorted(set(lens)))
        self.n_steps = 0
        self.prev: Optional[Tensor] = None
        self.rel: List[Tensor] = []
        self.cos: List[Tensor] = []
        self.states: Dict[int, Tensor] = {}
        self.logits: Dict[int, Tensor] = {}
        self.entropies: Dict[int, Tensor] = {}
        self.nll: Dict[int, Tensor] = {}

    def add(self, r: int, state: Tensor, lens_fn: Callable[[Tensor], Tensor]) -> None:
        self.n_steps = r
        cur = state.detach().float()
        if self.prev is not None:
            self.rel.append((cur - self.prev).norm(dim=-1) / self.prev.norm(dim=-1).clamp_min(1e-12))
            self.cos.append(F.cosine_similarity(cur, self.prev, dim=-1))
        self.prev = cur
        rec = self.record
        if rec.step_states:
            self.states[r] = store(state, rec, self.last_idx)
        if r in self.lens_steps:
            logits = lens_fn(state)
            self.entropies[r] = self._out(mask_pad(token_entropy(logits), self.mask))
            self.nll[r] = self._out(mask_pad(token_nll(logits, self.input_ids), self.mask, shift=True))
            if rec.keep_step_logits:
                self.logits[r] = store(logits, rec, positions=False)

    def _out(self, t: Tensor) -> Tensor:
        return t.cpu() if self.record.offload else t

    def fill(self, res: TraceResult) -> None:
        B, S = self.input_ids.shape
        empty = self.input_ids.new_empty((0, B, S), dtype=torch.float32)
        res.rel_state_deltas = self._out(mask_pad(torch.stack(self.rel) if self.rel else empty, self.mask))
        res.state_cos_sims = self._out(mask_pad(torch.stack(self.cos) if self.cos else empty, self.mask))
        res.step_hidden_states, res.step_logits = self.states, self.logits
        res.step_entropies, res.step_token_nll = self.entropies, self.nll
        res.lens_steps = self.lens_steps
        res.attention_mask = None if self.mask is None else self.mask.detach().cpu()
        self.prev = None


# --------------------------------------------------------------------------------------------- adapter


class LoopedModelAdapter(abc.ABC):
    """Common interface: ``forward_with_trace`` (virtual unrolling + edits) and ``generate_at_step``."""

    arch: str = ""
    supported_sites: Tuple[str, ...] = ()
    num_core_layers: int
    num_heads: int
    head_dim: int
    hidden_size: int
    default_steps: int

    def __init__(self, model: torch.nn.Module, tokenizer=None, alias: Optional[str] = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.alias = alias
        self._handles: list = []
        self._state: Optional[_Session] = None

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @abc.abstractmethod
    def forward_with_trace(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        num_steps: Optional[int] = None,
        record: Optional[RecordSpec] = None,
        interventions: Sequence[InterventionSpec] = (),
        **forward_kwargs,
    ) -> TraceResult: ...

    @abc.abstractmethod
    def generate_at_step(self, input_ids: Tensor, num_steps: int, max_new_tokens: int = 64, **gen_kwargs): ...

    @abc.abstractmethod
    def _register_hooks(self, s: _Session) -> None:
        """Register hooks for session ``s``; every handle must be appended to ``self._handles``."""

    def has_active_hooks(self) -> bool:
        return bool(self._handles) or self._state is not None

    def _check_spec(self, spec: InterventionSpec) -> None:
        if spec.site not in self.supported_sites:
            raise ValueError(f"{self.arch} does not support site={spec.site!r}")
        if spec.layer is not None and not 0 <= spec.layer < self.num_core_layers:
            raise ValueError(f"layer {spec.layer} outside 0..{self.num_core_layers - 1}")
        if spec.site == "head" and not 0 <= spec.head < self.num_heads:
            raise ValueError(f"head {spec.head} outside 0..{self.num_heads - 1}")
        if spec.steps is not None and min(spec.steps) < 1:
            raise ValueError("loop steps are 1-indexed")
        dim = self.head_dim if spec.site == "head" else self.hidden_size
        if spec.delta is not None and spec.delta.shape[-1] != dim:
            raise ValueError(f"delta last dim {spec.delta.shape[-1]} != {dim}")
        if spec.matrix is not None and tuple(spec.matrix.shape) != (dim, dim):
            raise ValueError(f"matrix shape {tuple(spec.matrix.shape)} != {(dim, dim)}")

    @contextmanager
    def _session(self, record, interventions, attention_mask=None, **extra):
        if self.has_active_hooks():
            raise RuntimeError("nested/leaked hook session on this adapter")
        for spec in interventions:
            self._check_spec(spec)
        ops = [_PreparedOp(spec, self.device) for spec in interventions]
        s = _Session(record=record, ops=ops, last_idx=last_index(attention_mask), extra=extra)
        self._state = s
        try:
            self._register_hooks(s)
            yield s
        finally:
            for h in self._handles:
                h.remove()
            self._handles.clear()
            self._state = None

    def _edit_heads(self, s: _Session, module, args):
        """Forward pre-hook on the attention output projection: input [B, S, H*head_dim]."""
        y = args[0]
        B, S, _ = y.shape
        heads = y.view(B, S, self.num_heads, self.head_dim)
        ops = s.select("head", s.r, s.l)
        if ops:
            heads = heads.clone()
            for op in ops:
                heads[:, :, op.spec.head] = op.apply(heads[:, :, op.spec.head], s.last_idx)
        if s.wants("head_outputs", s.r, s.l):
            s.head_outputs[(s.r, s.l)] = s.keep(heads)
        return (heads.reshape(B, S, -1),) + tuple(args[1:]) if ops else None
