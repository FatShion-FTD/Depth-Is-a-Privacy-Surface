"""Phase 2 defenses: step-indexed retain-preserving LoopNull erasure and the privacy-gated halting floor."""

from .halting_floor import ExitLog, PrivacyGatedHaltingController, ouro_exit_policy, pareto_mask, token_weighted_exit
from .loopnull import (
    EraserFit,
    EraserGeometry,
    LinearRiskGate,
    LoopNullFitResult,
    LoopNullStack,
    LowRankEraser,
    MLPProbeConfig,
    RidgeProbe,
    StepBatch,
    auc_score,
    build_geometry,
    calibrate_threshold,
    compose_gated,
    evaluate_representation_erasure,
    fit_eraser,
    fit_loopnull,
    linear_signal,
    make_group_folds,
    mlp_oof_scores,
    next_token_kl,
    rel_perturbation,
    ridge_oof_scores,
)
from .runtime import CollectedStates, GenerationProxy, collect_states, iter_batches, run_forward, stop_token_ids

__all__ = [
    "LowRankEraser", "EraserGeometry", "EraserFit", "LoopNullStack", "LoopNullFitResult", "StepBatch",
    "LinearRiskGate", "MLPProbeConfig", "RidgeProbe", "build_geometry", "fit_eraser", "fit_loopnull",
    "calibrate_threshold", "linear_signal", "make_group_folds", "auc_score", "ridge_oof_scores", "mlp_oof_scores",
    "evaluate_representation_erasure", "rel_perturbation", "next_token_kl", "compose_gated",
    "ExitLog", "ouro_exit_policy", "PrivacyGatedHaltingController", "pareto_mask", "token_weighted_exit",
    "CollectedStates", "GenerationProxy", "collect_states", "iter_batches", "run_forward", "stop_token_ids",
]  # fmt: skip
