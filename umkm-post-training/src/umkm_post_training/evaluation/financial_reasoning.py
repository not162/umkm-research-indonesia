"""Financial reasoning, business logic, instruction adherence, and general capability checks."""

from __future__ import annotations

from typing import Any

import pandas as pd

from umkm_post_training.data.schema import (
    coerce_umkm_numeric,
    normalize_business_name,
    normalize_placeholders,
)
from umkm_post_training.datasets.sft import LANGUAGE_TEMPLATES, _classify_financial_row
from umkm_post_training.evaluation.numerical import evaluate_numerical_margin

LABEL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "success": ("sukses", "successful", "menguntungkan", "profitable"),
    "loss": ("perlu perbaikan", "needs improvement", "peryogi dilereskeun", "butuh didandani", "rugi", "loss"),
    "anomaly": (
        "audit",
        "anomali",
        "anomaly",
        "inconsistency",
        "kateucocogan",
        "kejanggalan",
        "pamariksaan",
        "pamriksan",
    ),
}


def extract_predicted_category(text: str) -> str | None:
    """Detect predicted financial status category from response text."""
    low = text.lower()
    # Check anomaly and loss keywords before success so disclaimers are respected
    for label in ("anomaly", "loss", "success"):
        if any(kw in low for kw in LABEL_KEYWORDS[label]):
            return label
    return None


def build_umkm_eval_suite(
    test_df: pd.DataFrame,
    language: str = "indonesia",
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Build isolated evaluation items from held-out test_df (never train_df)."""
    if language not in LANGUAGE_TEMPLATES:
        raise ValueError(f"Unsupported language '{language}'")
    tpl = LANGUAGE_TEMPLATES[language]

    clean_df, _ = normalize_placeholders(test_df)
    num_df = coerce_umkm_numeric(clean_df).dropna(subset=["id_umkm", "nama_usaha", "omset", "laba"])
    subset = num_df.head(limit)

    items: list[dict[str, Any]] = []
    for _, row in subset.iterrows():
        nama = normalize_business_name(row["nama_usaha"])
        jenis_raw = row.get("jenis_usaha")
        jenis = tpl.sector_fallback if pd.isna(jenis_raw) or not str(jenis_raw).strip() else str(jenis_raw).strip()
        omset = int(round(float(row["omset"])))
        laba = int(round(float(row["laba"])))
        biaya_val = row.get("biaya_karyawan")
        biaya_num = float(biaya_val) if pd.notna(biaya_val) else None
        biaya_int = int(round(biaya_num)) if biaya_num is not None else 0

        expected_cat, anomaly_reason, expected_margin = _classify_financial_row(float(omset), float(laba), biaya_num)
        input_text = tpl.input_fmt.format(nama=nama, jenis=jenis, omset=omset, laba=laba, biaya=biaya_int)
        prompt = f"{tpl.instruction}\n{input_text}"
        items.append(
            {
                "sample_id": f"{language}_{row['id_umkm']}",
                "id_umkm": str(row["id_umkm"]),
                "language": language,
                "prompt": prompt,
                "expected_category": expected_cat,
                "expected_margin_pct": expected_margin,
                "anomaly_reason": anomaly_reason,
                "omset": omset,
                "laba": laba,
                "biaya_karyawan": biaya_int,
            }
        )
    return items


def evaluate_financial_item(item: dict[str, Any], prediction: str) -> dict[str, Any]:
    """Score financial reasoning, numerical accuracy, business logic, and instruction adherence."""
    expected_cat = item["expected_category"]
    pred_cat = extract_predicted_category(prediction)
    non_empty = len(prediction.strip()) >= 15

    # Financial reasoning: correct classification
    reasoning_pass = pred_cat == expected_cat

    # Business logic: must NOT mark net loss or accounting impossibility as success
    if expected_cat in ("loss", "anomaly"):
        business_logic_pass = pred_cat != "success" and pred_cat is not None
    else:
        business_logic_pass = pred_cat == "success"

    # Numerical accuracy: margin check for non-anomaly items; for anomalies, allow margin or explicit audit flag
    margin_res = evaluate_numerical_margin(prediction, float(item["expected_margin_pct"]))
    if expected_cat == "anomaly":
        numerical_pass = margin_res["passed"] or (pred_cat == "anomaly")
    else:
        numerical_pass = margin_res["passed"]

    # Instruction adherence: valid non-empty text containing an explicit status decision
    instruction_pass = non_empty and (pred_cat is not None)

    return {
        "sample_id": item["sample_id"],
        "id_umkm": item.get("id_umkm"),
        "language": item["language"],
        "expected_label": expected_cat,
        "predicted_label": pred_cat,
        "financial_reasoning_pass": bool(reasoning_pass),
        "business_logic_pass": bool(business_logic_pass),
        "numerical_accuracy_pass": bool(numerical_pass),
        "instruction_following_pass": bool(instruction_pass),
        "passed": bool(reasoning_pass and business_logic_pass and instruction_pass),
        "failure_reason": None if reasoning_pass else f"expected_{expected_cat}_got_{pred_cat}",
        "prompt": item["prompt"],
        "prediction": prediction,
    }


def build_general_capability_items() -> list[dict[str, Any]]:
    """Return lightweight general capability preservation checks (Phase 8.2)."""
    return [
        {
            "sample_id": "gen_001",
            "capability": "general_capability",
            "language": "indonesia",
            "prompt": "Apa perbedaan utama antara omset (pendapatan kotor) dan laba bersih dalam akuntansi usaha? Jawab ringkas.",
            "required_keywords_any": ["biaya", "pengeluaran", "beban", "bersih", "kotor"],
        },
        {
            "sample_id": "gen_002",
            "capability": "general_capability",
            "language": "english",
            "prompt": "Briefly explain why positive revenue alone does not guarantee positive net profit.",
            "required_keywords_any": ["cost", "expense", "expenses", "exceed", "loss"],
        },
        {
            "sample_id": "gen_003",
            "capability": "general_capability",
            "language": "indonesia",
            "prompt": "Sebutkan dua manfaat pencatatan pembukuan terpisah antara uang pribadi dan kas usaha UMKM.",
            "required_keywords_any": ["kas", "audit", "keuangan", "pajak", "arus", "evaluasi", "modal"],
        },
    ]


def evaluate_general_item(item: dict[str, Any], prediction: str) -> dict[str, Any]:
    """Check whether response demonstrates coherent domain-agnostic reasoning without collapse."""
    low = prediction.lower().strip()
    has_keyword = any(kw in low for kw in item["required_keywords_any"])
    coherent_length = len(low.split()) >= 5
    passed = has_keyword and coherent_length
    return {
        "sample_id": item["sample_id"],
        "capability": "general_capability",
        "language": item.get("language", "indonesia"),
        "passed": bool(passed),
        "expected_label": "coherent_explanation",
        "predicted_label": "coherent" if passed else "incoherent_or_missing_concept",
        "failure_reason": None if passed else "general_capability_degradation",
        "prompt": item["prompt"],
        "prediction": prediction,
    }
