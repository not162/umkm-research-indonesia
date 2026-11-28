"""Missing value analysis, duplicate detection, and accounting anomaly checks (no naive imputation)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def analyze_missingness(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Compute exact null counts and percentages per column without imputing values."""
    total = max(len(df), 1)
    report: dict[str, dict[str, float | int]] = {}
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        report[col] = {
            "missing_count": null_count,
            "missing_pct": round((null_count / total) * 100.0, 4),
        }
    return report


def detect_duplicates(df: pd.DataFrame, entity_col: str = "id_umkm") -> dict[str, Any]:
    """Detect exact row duplicates and non-null entity ID duplicates."""
    exact_row_dups = int(df.duplicated().sum())
    if entity_col not in df.columns:
        return {
            "exact_row_duplicates": exact_row_dups,
            "entity_col": entity_col,
            "missing_entity_ids": len(df),
            "duplicate_non_null_entity_ids": 0,
            "unique_non_null_entities": 0,
        }

    missing_ids = int(df[entity_col].isna().sum())
    non_null = df[entity_col].dropna()
    dup_entity_ids = int(non_null.duplicated().sum())
    return {
        "exact_row_duplicates": exact_row_dups,
        "entity_col": entity_col,
        "missing_entity_ids": missing_ids,
        "duplicate_non_null_entity_ids": dup_entity_ids,
        "unique_non_null_entities": int(non_null.nunique()),
    }


def detect_accounting_anomalies(df: pd.DataFrame) -> dict[str, Any]:
    """Identify financial & accounting inconsistencies in numeric UMKM columns."""
    omset = pd.to_numeric(df["omset"], errors="coerce") if "omset" in df.columns else pd.Series(dtype=float)
    laba = pd.to_numeric(df["laba"], errors="coerce") if "laba" in df.columns else pd.Series(dtype=float)
    biaya = pd.to_numeric(df["biaya_karyawan"], errors="coerce") if "biaya_karyawan" in df.columns else pd.Series(dtype=float)

    valid_ol = omset.notna() & laba.notna()
    valid_olb = valid_ol & biaya.notna()

    neg_laba = valid_ol & (laba < 0)
    zero_neg_omset = omset.notna() & (omset <= 0)
    zero_omset_pos_laba = valid_ol & (omset <= 0) & (laba > 0)
    laba_gt_omset = valid_ol & (laba > omset)
    cost_gt_omset_pos_laba = valid_olb & (biaya > omset) & (laba > 0)
    high_rev_extreme_loss = valid_ol & (omset > 100_000_000) & (laba < -10_000_000)

    total = max(len(df), 1)
    counts = {
        "negative_laba": int(neg_laba.sum()),
        "zero_or_negative_omset": int(zero_neg_omset.sum()),
        "zero_or_negative_omset_with_positive_laba": int(zero_omset_pos_laba.sum()),
        "laba_exceeds_omset": int(laba_gt_omset.sum()),
        "biaya_karyawan_exceeds_omset_with_positive_laba": int(cost_gt_omset_pos_laba.sum()),
        "high_revenue_extreme_loss": int(high_rev_extreme_loss.sum()),
    }
    rates = {k: round(v / total, 4) for k, v in counts.items()}
    any_anomaly = zero_omset_pos_laba | laba_gt_omset | cost_gt_omset_pos_laba

    return {
        "total_rows": int(len(df)),
        "valid_omset_laba_rows": int(valid_ol.sum()),
        "anomaly_counts": counts,
        "anomaly_rates": rates,
        "rows_with_accounting_impossibility": int(any_anomaly.sum()),
    }


def run_quality_audit(
    df: pd.DataFrame,
    entity_col: str = "id_umkm",
    placeholder_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Execute complete Phase 2 data quality audit."""
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "placeholder_normalized_counts": placeholder_counts or {},
        "missingness": analyze_missingness(df),
        "duplicates": detect_duplicates(df, entity_col=entity_col),
        "accounting_anomalies": detect_accounting_anomalies(df),
    }
