"""Multi-source UMKM dataset fusion across primary, Pondok Gede, Promo, and Survey sources."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from umkm_post_training.data.schema import coerce_umkm_numeric, normalize_placeholders


def _normalize_channel(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower().fillna("unknown")


def build_channel_fusion_priors(supporting_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate channel-level retail & promotion priors from supporting Excel datasets."""
    rows: list[pd.DataFrame] = []

    pondok = supporting_dfs.get("pondok_gede_sales")
    if pondok is not None and not pondok.empty and "Channel_Penjualan" in pondok.columns:
        p = pondok.copy()
        p["channel_key"] = _normalize_channel(p["Channel_Penjualan"])
        p_agg = (
            p.groupby("channel_key", as_index=False)
            .agg(
                pondok_tx_count=("Invoice_ID", "count"),
                pondok_avg_ticket=("Total_Penjualan", "mean"),
            )
        )
        rows.append(p_agg)

    promo = supporting_dfs.get("promosi_sales")
    if promo is not None and not promo.empty and "sales_channel" in promo.columns:
        pr = promo.copy()
        pr["channel_key"] = _normalize_channel(pr["sales_channel"])
        pr_agg = (
            pr.groupby("channel_key", as_index=False)
            .agg(
                promo_tx_count=("transaction_id", "count"),
                promo_avg_discount_rate=("discount_rate", "mean"),
                promo_avg_net_sales=("net_sales", "mean"),
            )
        )
        rows.append(pr_agg)

    if not rows:
        return pd.DataFrame(columns=["channel_key"])

    merged = rows[0]
    for nxt in rows[1:]:
        merged = pd.merge(merged, nxt, on="channel_key", how="outer")
    return merged.fillna(0.0)


def fuse_umkm_sources(
    primary_df: pd.DataFrame,
    supporting_dfs: dict[str, pd.DataFrame],
    fit_priors_on_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fuse primary UMKM records with supporting channel priors and engineered ratios.

    When fit_priors_on_df is provided (recommended for ML splits), group-level sector priors
    are estimated ONLY from fit_priors_on_df to prevent train->test leakage.
    """
    clean_df, _ = normalize_placeholders(primary_df)
    num_df = coerce_umkm_numeric(clean_df)

    # Missingness indicator count per row (informative missingness per ML best practices)
    num_df["missing_field_count"] = num_df.isna().sum(axis=1).astype(float)

    # Pre-profit structural ratios (exclude 'laba' so fused features remain leak-free for profit prediction)
    num_df["total_workers"] = (
        num_df["tenaga_kerja_perempuan"].fillna(0.0) + num_df["tenaga_kerja_laki_laki"].fillna(0.0)
    )
    num_df["female_worker_ratio"] = np.where(
        num_df["total_workers"] > 0,
        num_df["tenaga_kerja_perempuan"].fillna(0.0) / num_df["total_workers"],
        0.0,
    )
    num_df["asset_turnover_ratio"] = np.where(
        num_df["aset"].fillna(0.0) > 0,
        num_df["omset"].fillna(0.0) / num_df["aset"].replace(0, np.nan),
        0.0,
    )
    num_df["revenue_per_worker"] = np.where(
        num_df["total_workers"] > 0,
        num_df["omset"].fillna(0.0) / num_df["total_workers"].replace(0, np.nan),
        0.0,
    )
    num_df["revenue_per_customer"] = np.where(
        num_df["jumlah_pelanggan"].fillna(0.0) > 0,
        num_df["omset"].fillna(0.0) / num_df["jumlah_pelanggan"].replace(0, np.nan),
        0.0,
    )

    # Join external supporting channel priors (independent external tables)
    channel_priors = build_channel_fusion_priors(supporting_dfs)
    num_df["channel_key"] = _normalize_channel(num_df["marketplace"])
    expected_channel_cols = [
        "pondok_tx_count",
        "pondok_avg_ticket",
        "promo_tx_count",
        "promo_avg_discount_rate",
        "promo_avg_net_sales",
    ]
    if not channel_priors.empty:
        num_df = num_df.merge(channel_priors, on="channel_key", how="left")
    for col in expected_channel_cols:
        if col not in num_df.columns:
            num_df[col] = 0.0
        else:
            num_df[col] = num_df[col].fillna(0.0)

    # Train-only sector omset prior (strict featurization ordering)
    ref_df = fit_priors_on_df if fit_priors_on_df is not None else num_df
    ref_clean, _ = normalize_placeholders(ref_df)
    ref_num = coerce_umkm_numeric(ref_clean)
    sector_prior = (
        ref_num.dropna(subset=["jenis_usaha", "omset"])
        .groupby("jenis_usaha", observed=True)["omset"]
        .median()
        .rename("sector_median_omset_prior")
    )
    global_med = float(ref_num["omset"].median()) if ref_num["omset"].notna().any() else 0.0
    num_df["sector_median_omset_prior"] = (
        pd.to_numeric(num_df["jenis_usaha"].map(sector_prior), errors="coerce")
        .astype("float64")
        .fillna(global_med)
    )
    return num_df


def summarize_multisource_fusion(
    primary_df: pd.DataFrame,
    supporting_dfs: dict[str, pd.DataFrame],
    fused_df: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize record counts and channel alignment coverage across fused UMKM sources."""
    channel_priors = build_channel_fusion_priors(supporting_dfs)
    matched_channels = sorted(set(fused_df["channel_key"].dropna()) & set(channel_priors["channel_key"])) if not channel_priors.empty else []

    survey = supporting_dfs.get("success_survey")
    survey_success_rate = (
        round(float(pd.to_numeric(survey["Success"], errors="coerce").mean()), 4)
        if survey is not None and "Success" in survey.columns
        else None
    )

    return {
        "source_row_counts": {
            "primary_umkm": int(len(primary_df)),
            **{k: int(len(v)) for k, v in supporting_dfs.items()},
        },
        "fused_row_count": int(len(fused_df)),
        "fused_feature_count": int(len(fused_df.columns)),
        "channel_priors_rows": int(len(channel_priors)),
        "matched_marketplaces": matched_channels,
        "survey_baseline_success_rate": survey_success_rate,
    }
