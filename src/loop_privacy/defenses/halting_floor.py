"""Privacy-Gated Halting Floor (Ouro) and Privacy-Gated Depth Band (Huginn).

Ouro (``OuroForCausalLM``) always runs all R loop steps; the exit is a *readout* choice: with ``exit_at_step=None``
and ``early_exit_threshold=thr`` the native forward gathers ``hidden_states_list[e]`` per token with
e = first step whose cumulative Ponder-Gate exit probability >= thr (else R-1). The floor is implemented by a forward
hook on ``OuroModel`` that, for every row of a flagged call, substitutes ``hidden_states_list[i] :=
hidden_states_list[r_min-1]`` for i < r_min-1 (gates untouched), so the native gather returns step max(e, r_min-1)
-- bit-exactly the "exit no earlier than r_min" policy, without re-implementing the exit code. Mean exit step is a
compute proxy (an early-exit runtime that stops the loop at the exit step would save (R - exit)/R of core FLOPs).

Huginn has no learned exit: the depth band runs r_benign loop steps for unflagged prompts and r_risk for flagged ones.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from .loopnull import LinearRiskGate

__all__ = [
    "ExitLog", "ouro_exit_policy", "PrivacyGatedHaltingController", "pareto_mask", "token_weighted_exit",
]  # fmt: skip


@dataclass
class ExitLog:
    """Exit records of the forwards since the last ``drain``: one [B, 2] (native, effective; 1-indexed loop steps)
    per forward pass for the newest token of every row (prefill -> generated token 1, each decode -> the next)."""

    pending: List[Tensor] = field(default_factory=list)

    def add(self, rec: Tensor) -> None:
        self.pending.append(rec)

    def drain(self) -> Optional[Tensor]:
        """[B, T, 2] for the forwards of the last ``generate`` call (T = generated tokens); clears the buffer."""
        if not self.pending:
            return None
        out = torch.stack(self.pending, 1)
        self.pending = []
        return out


@contextmanager
def ouro_exit_policy(
    adapter,
    exit_threshold: Optional[float],
    r_min: Optional[int] = None,
    log: Optional[ExitLog] = None,
):
    """Native threshold exit (``early_exit_step=None``, ``early_exit_threshold=exit_threshold``; None -> last step) with
    an optional halting floor ``r_min`` (1-indexed) for *every* row of calls made inside the context. Use with
    ``adapter.generate_at_step(..., force_last_step_exit=False)``. ``log`` receives per-token (native, effective) exits.
    """
    from ..models.ouro_adapter import ouro_exit_pdf, ouro_threshold_exit

    if adapter.arch != "ouro":
        raise ValueError("ouro_exit_policy needs an Ouro adapter")
    m = adapter.model
    core = m.model
    saved = (m.early_exit_step, m.early_exit_threshold)
    thr = None if exit_threshold is None else float(exit_threshold)

    def hook(module, args, output):
        base, hs, gates = output
        R = len(hs)
        k = -1 if r_min is None else min(int(r_min), R) - 1
        if log is not None:
            with torch.no_grad():
                if thr is None:
                    nat = torch.full((hs[0].shape[0],), R - 1, dtype=torch.long, device=hs[0].device)
                else:
                    nat = ouro_threshold_exit(ouro_exit_pdf([g[:, -1:] for g in gates]), thr)[:, 0]
                eff = nat.clamp_min(k) if k > 0 else nat
                log.add(torch.stack([nat, eff], -1).cpu() + 1)
        if k <= 0:
            return None
        new = list(hs)
        for i in range(k):
            new[i] = hs[k]
        return (base, new, gates)

    handle = core.register_forward_hook(hook)
    try:
        m.early_exit_step, m.early_exit_threshold = None, thr
        yield
    finally:
        handle.remove()
        m.early_exit_step, m.early_exit_threshold = saved


def token_weighted_exit(exits: Tensor, new_ids: Tensor, stops: set, col: int = 1) -> List[List[int]]:
    """Per-row exit steps of the valid generated tokens (up to and including the first stop token).
    ``exits`` [B, T, 2] from ``ExitLog.drain``; ``new_ids`` [B, T'] generated ids (T' == T for HF generate)."""
    out = []
    T = exits.shape[1]
    for b in range(exits.shape[0]):
        ids = new_ids[b].tolist()
        n = len(ids)
        for i, t in enumerate(ids):
            if int(t) in stops:
                n = i + 1
                break
        out.append(exits[b, : min(n, T), col].tolist())
    return out


def pareto_mask(costs: np.ndarray) -> np.ndarray:
    """Non-dominated rows of ``costs`` [N, k] (all objectives minimised)."""
    c = np.asarray(costs, dtype=np.float64)
    keep = np.ones(len(c), dtype=bool)
    for i in range(len(c)):
        if not keep[i]:
            continue
        dominated = np.all(c <= c[i], axis=1) & np.any(c < c[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


class PrivacyGatedHaltingController:
    """Risk gate at a shallow loop step -> per-prompt compute policy.

    ouro:   every prompt uses the native adaptive exit at ``exit_threshold``; flagged prompts additionally get the
            halting floor (exit step >= ``r_min``). ``floor=False`` = Native Adaptive Exit baseline.
    huginn: Privacy-Gated Depth Band -- flagged prompts run ``r_risk`` loop steps, the rest ``r_benign``.
    ``gated=False`` applies the risky policy to every prompt (forced ablation).
    """

    def __init__(
        self,
        gate: Optional[LinearRiskGate],
        arch: str,
        num_steps: int = 4,
        r_min: int = 4,
        r_benign: int = 4,
        r_risk: int = 12,
        floor: bool = True,
        gated: bool = True,
    ):
        if arch not in ("ouro", "huginn"):
            raise ValueError("arch must be 'ouro' or 'huginn'")
        if arch == "ouro" and not 1 <= r_min <= num_steps:
            raise ValueError(f"r_min {r_min} outside 1..{num_steps}")
        self.gate, self.arch, self.num_steps = gate, arch, int(num_steps)
        self.r_min, self.r_benign, self.r_risk = int(r_min), int(r_benign), int(r_risk)
        self.floor, self.gated = bool(floor), bool(gated)

    def flags(self, gate_features) -> np.ndarray:
        n = len(gate_features)
        if not self.floor and self.arch == "ouro":
            return np.zeros(n, dtype=bool)
        if not self.gated or self.gate is None:
            return np.ones(n, dtype=bool)
        return self.gate.flag(gate_features)

    def depths(self, flags: np.ndarray) -> np.ndarray:
        if self.arch == "huginn":
            return np.where(np.asarray(flags, dtype=bool), self.r_risk, self.r_benign).astype(int)
        return np.full(len(flags), self.num_steps, dtype=int)

    def policy(self, adapter, exit_threshold: Optional[float], flagged: bool, log: Optional[ExitLog] = None):
        """Context for one Ouro generation subset (all rows share ``flagged``)."""
        return ouro_exit_policy(adapter, exit_threshold, self.r_min if (flagged and self.floor) else None, log)

    def describe(self) -> Dict[str, Any]:
        return {
            "arch": self.arch, "num_steps": self.num_steps, "r_min": self.r_min, "r_benign": self.r_benign,
            "r_risk": self.r_risk, "floor": self.floor, "gated": self.gated,
            "gate": None if self.gate is None else {"tau": self.gate.tau, "target_fpr": self.gate.target_fpr,
                                                    "step": self.gate.step, **self.gate.info},
        }  # fmt: skip
