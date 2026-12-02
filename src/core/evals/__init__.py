"""Motor de evaluación y backtesting walk-forward (Pilar 3)."""

from src.core.evals.audit import (
    audit_sealed_production_predictions,
    purge_expired_context_signals,
)
from src.core.evals.metrics import (
    binary_metrics,
    clip_probs,
    count_metrics,
    derive_dnb_from_1x2,
    evaluate_all_football_markets,
    expected_calibration_error,
    multiclass_brier_score,
    multiclass_log_loss,
    poisson_deviance,
    rps_score,
)
from src.core.evals.value import (
    ValueEvaluation,
    american_to_decimal,
    evaluate_selection_value,
    fair_decimal_odds,
    remove_vig_proportional,
)
from src.core.evals.walk_forward import (
    WalkForwardFold,
    build_season_walk_forward_folds,
    record_eval_run,
)

__all__ = [
    "ValueEvaluation",
    "WalkForwardFold",
    "american_to_decimal",
    "audit_sealed_production_predictions",
    "binary_metrics",
    "build_season_walk_forward_folds",
    "clip_probs",
    "count_metrics",
    "derive_dnb_from_1x2",
    "evaluate_all_football_markets",
    "evaluate_selection_value",
    "expected_calibration_error",
    "fair_decimal_odds",
    "multiclass_brier_score",
    "multiclass_log_loss",
    "poisson_deviance",
    "purge_expired_context_signals",
    "record_eval_run",
    "remove_vig_proportional",
    "rps_score",
]
