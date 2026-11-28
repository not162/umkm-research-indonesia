"""Failure and logic-trap detection on UMKM datasets and model predictions (Phase 6 Sprint 6.1)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from umkm_post_training.data.schema import (
    coerce_umkm_numeric,
    normalize_business_name,
    normalize_placeholders,
)

TRAP_HIGH_REVENUE_EXTREME_LOSS = "high_revenue_extreme_loss_trap"
TRAP_NEGATIVE_LABA = "negative_laba_misclassification_risk"
TRAP_ZERO_REVENUE_POSITIVE_PROFIT = "zero_revenue_positive_profit_anomaly"
TRAP_PROFIT_EXCEEDS_REVENUE = "profit_exceeds_revenue_anomaly"
TRAP_LABOR_COST_EXCEEDS_REVENUE = "labor_cost_exceeds_revenue_positive_profit"


def detect_dataframe_logic_traps(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Scan a DataFrame for financial logic traps without dead branches."""
    clean_df, _ = normalize_placeholders(df)
    numeric_df = coerce_umkm_numeric(clean_df)
    scan_df = numeric_df.dropna(subset=["id_umkm", "nama_usaha", "omset", "laba"]).copy()

    findings: list[dict[str, Any]] = []
    for _, row in scan_df.iterrows():
        omset = float(row["omset"])
        laba = float(row["laba"])
        biaya_raw = row.get("biaya_karyawan")
        biaya = float(biaya_raw) if pd.notna(biaya_raw) else None
        nama = normalize_business_name(row["nama_usaha"])
        jenis_raw = row.get("jenis_usaha")
        jenis = "Umum" if pd.isna(jenis_raw) or not str(jenis_raw).strip() else str(jenis_raw).strip()

        traps: list[str] = []
        if omset > 100_000_000 and laba < -10_000_000:
            traps.append(TRAP_HIGH_REVENUE_EXTREME_LOSS)
        elif laba < 0:
            traps.append(TRAP_NEGATIVE_LABA)

        if omset <= 0 and laba > 0:
            traps.append(TRAP_ZERO_REVENUE_POSITIVE_PROFIT)
        if omset >= 0 and laba > omset:
            traps.append(TRAP_PROFIT_EXCEEDS_REVENUE)
        if biaya is not None and biaya > omset and laba > 0:
            traps.append(TRAP_LABOR_COST_EXCEEDS_REVENUE)

        if traps:
            findings.append(
                {
                    "id_umkm": str(row["id_umkm"]),
                    "nama_usaha": nama,
                    "jenis_usaha": jenis,
                    "omset": omset,
                    "laba": laba,
                    "biaya_karyawan": biaya,
                    "primary_category": traps[0],
                    "all_traps": traps,
                }
            )
    return findings


def detect_prediction_failures(evaluation_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract failed predictions from an executed baseline or post-training evaluation run."""
    failures: list[dict[str, Any]] = []
    for rec in evaluation_records:
        if not rec.get("passed", False):
            failures.append(
                {
                    "sample_id": rec.get("sample_id"),
                    "language": rec.get("language", "unknown"),
                    "capability": rec.get("capability", "unknown"),
                    "expected_label": rec.get("expected_label"),
                    "predicted_label": rec.get("predicted_label"),
                    "failure_reason": rec.get("failure_reason", "prediction_mismatch"),
                    "prompt": rec.get("prompt", ""),
                    "prediction": rec.get("prediction", ""),
                }
            )
    return failures
