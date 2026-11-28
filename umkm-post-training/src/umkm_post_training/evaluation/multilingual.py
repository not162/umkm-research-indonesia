"""Independent per-language evaluation and cross-lingual consistency metrics (Phase 3.6 & 8.5)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import pandas as pd

from umkm_post_training.evaluation.financial_reasoning import (
    build_umkm_eval_suite,
    evaluate_financial_item,
)


def compute_cross_lingual_consistency(records_by_language: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Measure agreement of predicted status labels across languages for identical id_umkm entities."""
    entity_preds: dict[str, dict[str, str | None]] = defaultdict(dict)
    for lang, recs in records_by_language.items():
        for rec in recs:
            uid = rec.get("id_umkm")
            if uid:
                entity_preds[str(uid)][lang] = rec.get("predicted_label")

    multi_lang_entities = {uid: preds for uid, preds in entity_preds.items() if len(preds) >= 2}
    if not multi_lang_entities:
        return {"paired_entities": 0, "exact_agreement_rate": None}

    consistent = 0
    for preds in multi_lang_entities.values():
        vals = [v for v in preds.values() if v is not None]
        if len(vals) == len(preds) and len(set(vals)) == 1:
            consistent += 1

    return {
        "paired_entities": len(multi_lang_entities),
        "consistent_entities": consistent,
        "exact_agreement_rate": round(consistent / len(multi_lang_entities), 4),
    }


def evaluate_multilingual_suite(
    test_df: pd.DataFrame,
    predict_fn: Callable[[str], str],
    languages: list[str] | None = None,
    samples_per_language: int = 50,
) -> dict[str, Any]:
    """Evaluate model predictions independently on ID, EN, SU, and JV test items."""
    target_langs = languages or ["indonesia", "english", "sunda", "jawa"]
    per_language_metrics: dict[str, dict[str, Any]] = {}
    records_by_lang: dict[str, list[dict[str, Any]]] = {}

    for lang in target_langs:
        items = build_umkm_eval_suite(test_df, language=lang, limit=samples_per_language)
        if not items:
            per_language_metrics[lang] = {"count": 0, "score": 0.0}
            records_by_lang[lang] = []
            continue

        results: list[dict[str, Any]] = []
        for item in items:
            pred_text = predict_fn(item["prompt"])
            results.append(evaluate_financial_item(item, pred_text))

        n = len(results)
        per_language_metrics[lang] = {
            "count": n,
            "score": round(sum(r["passed"] for r in results) / n, 4),
            "financial_reasoning": round(sum(r["financial_reasoning_pass"] for r in results) / n, 4),
            "business_logic": round(sum(r["business_logic_pass"] for r in results) / n, 4),
            "numerical_accuracy": round(sum(r["numerical_accuracy_pass"] for r in results) / n, 4),
            "instruction_following": round(sum(r["instruction_following_pass"] for r in results) / n, 4),
            "item_outcomes": [1 if r["passed"] else 0 for r in results],
        }
        records_by_lang[lang] = results

    cross_lingual = compute_cross_lingual_consistency(records_by_lang)
    return {
        "per_language": per_language_metrics,
        "cross_lingual_consistency": cross_lingual,
        "records_by_language": records_by_lang,
    }
