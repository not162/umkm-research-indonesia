"""Tests for schema validation, missingness without imputation, duplicate detection, and accounting anomalies."""

from __future__ import annotations

import pandas as pd

from umkm_post_training.data.quality import (
    analyze_missingness,
    detect_accounting_anomalies,
    detect_duplicates,
    run_quality_audit,
)
from umkm_post_training.data.schema import (
    coerce_umkm_numeric,
    normalize_business_name,
    normalize_placeholders,
    validate_schema,
)


def test_schema_validation_and_placeholder_normalization(sample_umkm_df: pd.DataFrame) -> None:
    res = validate_schema(sample_umkm_df)
    assert res.passed is True
    assert res.row_count == 7

    clean_df, replaced = normalize_placeholders(sample_umkm_df)
    assert replaced["id_umkm"] == 2
    assert replaced["jenis_usaha"] == 1
    assert replaced["kapasitas_produksi"] == 1


def test_missingness_and_duplicate_detection_no_imputation(sample_umkm_df: pd.DataFrame) -> None:
    clean_df, replaced = normalize_placeholders(sample_umkm_df)
    num_df = coerce_umkm_numeric(clean_df)
    audit = run_quality_audit(num_df, entity_col="id_umkm", placeholder_counts=replaced)

    miss = analyze_missingness(num_df)
    # No naive imputation: 2 'unknown' id_umkm rows become NaN
    assert miss["id_umkm"]["missing_count"] == 2
    assert miss["kapasitas_produksi"]["missing_count"] == 1

    dups = detect_duplicates(num_df, entity_col="id_umkm")
    # Once 'unknown' is normalized to NaN, duplicate non-null IDs drop to 0
    assert dups["duplicate_non_null_entity_ids"] == 0
    assert dups["unique_non_null_entities"] == 5
    assert audit["accounting_anomalies"]["anomaly_counts"]["negative_laba"] == 2


def test_accounting_anomalies_and_name_normalization(sample_umkm_df: pd.DataFrame) -> None:
    num_df = coerce_umkm_numeric(sample_umkm_df)
    anomalies = detect_accounting_anomalies(num_df)
    counts = anomalies["anomaly_counts"]
    assert counts["zero_or_negative_omset_with_positive_laba"] == 1
    assert counts["laba_exceeds_omset"] == 1
    # Both row 1003 (biaya 12M > omset 3M) and row 1004 (biaya 1M > omset 0) have positive laba
    assert counts["biaya_karyawan_exceeds_omset_with_positive_laba"] == 2
    assert counts["high_revenue_extreme_loss"] == 1

    assert normalize_business_name("UD. UD. Alif Pamungkas") == "UD. Alif Pamungkas"
    assert normalize_business_name("UD. Maju") == "UD. Maju"
