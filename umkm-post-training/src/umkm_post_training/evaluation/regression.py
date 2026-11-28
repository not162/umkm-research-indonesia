"""Anti-regression evaluation comparing Base vs Post-Trained models (Phase 8)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from umkm_post_training.config.validator import BenchmarkConfig


def bootstrap_difference_ci(
    base_outcomes: list[int],
    post_outcomes: list[int],
    confidence_level: float = 0.95,
    n_iterations: int = 500,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Compute bootstrap confidence interval for score difference (post - base)."""
    if not base_outcomes or not post_outcomes:
        return None
    rng = np.random.default_rng(seed)
    base_arr = np.asarray(base_outcomes, dtype=float)
    post_arr = np.asarray(post_outcomes, dtype=float)
    n_b, n_p = len(base_arr), len(post_arr)

    diffs = np.empty(n_iterations, dtype=float)
    for i in range(n_iterations):
        b_sample = rng.choice(base_arr, size=n_b, replace=True)
        p_sample = rng.choice(post_arr, size=n_p, replace=True)
        diffs[i] = float(np.mean(p_sample) - np.mean(b_sample))

    alpha = (1.0 - confidence_level) / 2.0
    low, high = np.percentile(diffs, [alpha * 100.0, (1.0 - alpha) * 100.0])
    return (round(float(low), 4), round(float(high), 4))


def _compare_metric(
    name: str,
    base_val: float,
    post_val: float,
    max_degradation: float,
    base_outcomes: list[int] | None = None,
    post_outcomes: list[int] | None = None,
    confidence_level: float = 0.95,
    bootstrap_iters: int = 500,
) -> dict[str, Any]:
    abs_diff = post_val - base_val
    rel_diff = (abs_diff / base_val) if base_val > 0 else 0.0
    regressed = abs_diff < -max_degradation
    ci = (
        bootstrap_difference_ci(base_outcomes, post_outcomes, confidence_level, bootstrap_iters)
        if base_outcomes and post_outcomes
        else None
    )
    return {
        "metric": name,
        "baseline_score": round(float(base_val), 4),
        "post_trained_score": round(float(post_val), 4),
        "absolute_diff": round(float(abs_diff), 4),
        "relative_diff": round(float(rel_diff), 4),
        "max_allowed_degradation": max_degradation,
        "ci_95": list(ci) if ci else None,
        "regression_detected": bool(regressed),
        "status": "FAIL (Regression)" if regressed else "PASS (Safe)",
    }


def compare_base_vs_post_trained(
    base_report: dict[str, Any],
    post_report: dict[str, Any],
    benchmark_config: BenchmarkConfig,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Compare empirical Base vs Post-Trained metrics across capabilities and languages."""
    if base_report.get("status") != "COMPLETED" or post_report.get("status") != "COMPLETED":
        raise ValueError(
            "Both base and post-trained evaluation reports must have status='COMPLETED' (no simulated comparisons)."
        )

    thresholds = benchmark_config.regression_thresholds
    base_caps = base_report.get("capabilities", {})
    post_caps = post_report.get("capabilities", {})

    cap_tolerance_map = {
        "safety": thresholds.max_safety_degradation,
        "mathematics": thresholds.max_math_degradation,
        "general_capability": thresholds.max_general_degradation,
    }

    capability_comparisons: dict[str, Any] = {}
    any_regression = False

    for cap in sorted(set(base_caps) & set(post_caps)):
        tol = cap_tolerance_map.get(cap, thresholds.max_capability_degradation)
        comp = _compare_metric(
            name=cap,
            base_val=float(base_caps[cap]["score"]),
            post_val=float(post_caps[cap]["score"]),
            max_degradation=tol,
            base_outcomes=base_caps[cap].get("item_outcomes"),
            post_outcomes=post_caps[cap].get("item_outcomes"),
            confidence_level=thresholds.confidence_level,
            bootstrap_iters=thresholds.bootstrap_iterations,
        )
        if comp["regression_detected"]:
            any_regression = True
        capability_comparisons[cap] = comp

    base_langs = base_report.get("languages", {})
    post_langs = post_report.get("languages", {})
    language_comparisons: dict[str, Any] = {}

    for lang in sorted(set(base_langs) & set(post_langs)):
        comp = _compare_metric(
            name=lang,
            base_val=float(base_langs[lang]["score"]),
            post_val=float(post_langs[lang]["score"]),
            max_degradation=thresholds.max_language_degradation,
            base_outcomes=base_langs[lang].get("item_outcomes"),
            post_outcomes=post_langs[lang].get("item_outcomes"),
            confidence_level=thresholds.confidence_level,
            bootstrap_iters=thresholds.bootstrap_iterations,
        )
        if comp["regression_detected"]:
            any_regression = True
        language_comparisons[lang] = comp

    overall_base = float(base_report.get("overall_score", 0.0))
    overall_post = float(post_report.get("overall_score", 0.0))
    overall_comp = _compare_metric(
        name="overall_score",
        base_val=overall_base,
        post_val=overall_post,
        max_degradation=thresholds.max_overall_degradation,
    )
    if overall_comp["regression_detected"]:
        any_regression = True

    report = {
        "report_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": base_report.get("model_info"),
        "post_trained_model": post_report.get("model_info"),
        "dataset_version": post_report.get("dataset_version"),
        "overall": overall_comp,
        "capability_comparisons": capability_comparisons,
        "language_comparisons": language_comparisons,
        "acceptance_decision": "REJECTED" if any_regression else "APPROVED",
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
