"""Recursive failure detection, error taxonomy, correction synthesis, and dataset versioning."""

from __future__ import annotations

from umkm_post_training.recursive.correction_generation import (
    apply_human_review_decisions,
    generate_corrective_pairs,
)
from umkm_post_training.recursive.error_analysis import analyze_error_taxonomy
from umkm_post_training.recursive.failure_detection import (
    TRAP_HIGH_REVENUE_EXTREME_LOSS,
    TRAP_LABOR_COST_EXCEEDS_REVENUE,
    TRAP_NEGATIVE_LABA,
    TRAP_PROFIT_EXCEEDS_REVENUE,
    TRAP_ZERO_REVENUE_POSITIVE_PROFIT,
    detect_dataframe_logic_traps,
    detect_prediction_failures,
)
from umkm_post_training.recursive.versioning import export_versioned_corrections

__all__ = [
    "TRAP_HIGH_REVENUE_EXTREME_LOSS",
    "TRAP_LABOR_COST_EXCEEDS_REVENUE",
    "TRAP_NEGATIVE_LABA",
    "TRAP_PROFIT_EXCEEDS_REVENUE",
    "TRAP_ZERO_REVENUE_POSITIVE_PROFIT",
    "analyze_error_taxonomy",
    "apply_human_review_decisions",
    "detect_dataframe_logic_traps",
    "detect_prediction_failures",
    "export_versioned_corrections",
    "generate_corrective_pairs",
]
