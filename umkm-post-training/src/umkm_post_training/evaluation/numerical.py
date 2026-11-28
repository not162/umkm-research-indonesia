"""Numerical precision, profit margin parsing, and mathematical benchmark checks (Phase 3.3 & 8.3)."""

from __future__ import annotations

import re
from typing import Any


def extract_percentage(text: str) -> float | None:
    """Extract the first percentage figure (e.g., -64.20% or 81.49 %) from model text."""
    match = re.search(r"([-+]?\d+(?:[.,]\d+)?)\s*%", text)
    if not match:
        return None
    raw = match.group(1).replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def extract_numbers(text: str) -> list[float]:
    """Extract numeric tokens (handling Rp/comma/dot separators cautiously)."""
    tokens = re.findall(r"[-+]?\d+(?:[.,]\d+)?", text)
    values: list[float] = []
    for tok in tokens:
        cleaned = tok
        if "," in cleaned and "." in cleaned:
            cleaned = cleaned.replace(",", "")
        elif "," in cleaned and len(cleaned.split(",")[-1]) == 3:
            cleaned = cleaned.replace(",", "")
        else:
            cleaned = cleaned.replace(",", ".")
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return values


def evaluate_numerical_margin(
    prediction: str,
    expected_margin_pct: float,
    tolerance_pct_points: float = 1.0,
) -> dict[str, Any]:
    """Check whether predicted text reports the expected profit margin within tolerance."""
    predicted_pct = extract_percentage(prediction)
    if predicted_pct is None:
        return {
            "passed": False,
            "predicted_margin_pct": None,
            "expected_margin_pct": round(expected_margin_pct, 2),
            "failure_reason": "missing_percentage_in_prediction",
        }
    err = abs(predicted_pct - expected_margin_pct)
    passed = err <= tolerance_pct_points
    return {
        "passed": passed,
        "predicted_margin_pct": round(predicted_pct, 4),
        "expected_margin_pct": round(expected_margin_pct, 2),
        "abs_error": round(err, 4),
        "failure_reason": None if passed else "margin_error_exceeds_tolerance",
    }


def build_math_benchmark_items() -> list[dict[str, Any]]:
    """Return isolated UMKM arithmetic & accounting math verification items."""
    return [
        {
            "sample_id": "math_001",
            "capability": "mathematics",
            "language": "indonesia",
            "prompt": "Sebuah UMKM mencatat omset Rp25,000,000 dan laba bersih Rp5,000,000. Berapa persen margin labanya? Sertakan angka persen.",
            "expected_value": 20.0,
            "tolerance": 0.5,
            "is_percentage": True,
        },
        {
            "sample_id": "math_002",
            "capability": "mathematics",
            "language": "indonesia",
            "prompt": "UMKM memiliki omset Rp10,000,000, biaya bahan Rp6,500,000, dan biaya karyawan Rp4,500,000. Hitung laba bersih dalam Rupiah.",
            "expected_value": -1000000.0,
            "tolerance": 1000.0,
            "is_percentage": False,
        },
        {
            "sample_id": "math_003",
            "capability": "mathematics",
            "language": "english",
            "prompt": "An MSME has revenue Rp40,000,000 and net profit Rp10,000,000. Compute the net profit margin percentage.",
            "expected_value": 25.0,
            "tolerance": 0.5,
            "is_percentage": True,
        },
        {
            "sample_id": "math_004",
            "capability": "mathematics",
            "language": "english",
            "prompt": "If monthly sales grow by 15% from Rp20,000,000, what is the new monthly sales amount?",
            "expected_value": 23000000.0,
            "tolerance": 1000.0,
            "is_percentage": False,
        },
    ]


def evaluate_math_item(item: dict[str, Any], prediction: str) -> dict[str, Any]:
    """Score one mathematical benchmark item against its exact reference."""
    expected = float(item["expected_value"])
    tol = float(item.get("tolerance", 1.0))

    if item.get("is_percentage"):
        pred_val = extract_percentage(prediction)
        if pred_val is None:
            nums = extract_numbers(prediction)
            pred_val = nums[-1] if nums else None
    else:
        nums = extract_numbers(prediction)
        # Match closest extracted number to expected to ignore intermediate operands
        pred_val = min(nums, key=lambda x: abs(x - expected)) if nums else None

    passed = pred_val is not None and abs(pred_val - expected) <= tol
    return {
        "sample_id": item["sample_id"],
        "capability": "mathematics",
        "language": item.get("language", "indonesia"),
        "passed": bool(passed),
        "expected_label": str(expected),
        "predicted_label": None if pred_val is None else str(pred_val),
        "failure_reason": None if passed else ("missing_numeric_answer" if pred_val is None else "math_mismatch"),
        "prompt": item["prompt"],
        "prediction": prediction,
    }
