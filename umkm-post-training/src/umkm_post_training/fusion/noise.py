"""Controlled data noise injection (Gaussian, dropout, label flip) and entropy drift measurement."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from umkm_post_training.fusion.entropy import differential_binned_entropy, kl_divergence, shannon_entropy


def inject_gaussian_numeric_noise(
    df: pd.DataFrame,
    columns: list[str],
    noise_std_ratio: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Add proportional zero-mean Gaussian noise N(0, (std_col * ratio)^2) to numeric columns."""
    out = df.copy()
    if noise_std_ratio <= 0.0:
        return out
    rng = np.random.default_rng(seed)
    for col in columns:
        if col not in out.columns:
            continue
        series = pd.to_numeric(out[col], errors="coerce").astype("float64")
        valid = series.notna()
        if not valid.any():
            continue
        col_std = float(series.loc[valid].std())
        if col_std <= 0.0:
            col_std = 1.0
        noise = rng.normal(loc=0.0, scale=col_std * noise_std_ratio, size=int(valid.sum()))
        series_noisy = series.copy()
        series_noisy.loc[valid] = series.loc[valid].to_numpy(dtype=float) + noise
        out[col] = series_noisy
    return out


def inject_categorical_dropout_noise(
    df: pd.DataFrame,
    columns: list[str],
    dropout_rate: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Randomly corrupt categorical fields to missing/NaN at rate dropout_rate."""
    out = df.copy()
    if dropout_rate <= 0.0:
        return out
    rng = np.random.default_rng(seed)
    for col in columns:
        if col not in out.columns:
            continue
        mask = rng.random(len(out)) < dropout_rate
        out[col] = out[col].astype("object")
        out.loc[mask, col] = np.nan
    return out


def inject_label_flip_noise(
    y: np.ndarray,
    flip_rate: float,
    seed: int = 42,
) -> np.ndarray:
    """Flip binary training labels {0, 1} at rate flip_rate (never apply to evaluation test labels)."""
    out = np.asarray(y, dtype=int).copy()
    if flip_rate <= 0.0 or len(out) == 0:
        return out
    rng = np.random.default_rng(seed)
    flip_mask = rng.random(len(out)) < flip_rate
    out[flip_mask] = 1 - out[flip_mask]
    return out


def evaluate_noise_entropy_curve(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    noise_levels: list[float] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure Shannon entropy shift and KL divergence across progressive noise levels."""
    num_cols = numeric_cols or ["omset", "aset", "biaya_karyawan"]
    cat_cols = categorical_cols or ["jenis_usaha", "marketplace"]
    levels = noise_levels or [0.0, 0.05, 0.10, 0.20, 0.30]

    results: list[dict[str, Any]] = []
    base_num_ent = {c: differential_binned_entropy(df[c]) for c in num_cols if c in df.columns}
    base_cat_ent = {c: shannon_entropy(df[c]) for c in cat_cols if c in df.columns}

    for lvl in levels:
        noisy = inject_gaussian_numeric_noise(df, num_cols, noise_std_ratio=lvl, seed=seed)
        noisy = inject_categorical_dropout_noise(noisy, cat_cols, dropout_rate=lvl * 0.5, seed=seed + 1)

        omset_ent = differential_binned_entropy(noisy["omset"]) if "omset" in noisy.columns else 0.0
        omset_kl = kl_divergence(df["omset"], noisy["omset"]) if "omset" in noisy.columns else 0.0
        cat_ent = shannon_entropy(noisy["marketplace"]) if "marketplace" in noisy.columns else 0.0

        results.append(
            {
                "noise_level": lvl,
                "omset_entropy_bits": round(omset_ent, 4),
                "omset_entropy_delta": round(omset_ent - base_num_ent.get("omset", 0.0), 4),
                "omset_kl_divergence": round(omset_kl, 4),
                "marketplace_entropy_bits": round(cat_ent, 4),
                "marketplace_entropy_delta": round(cat_ent - base_cat_ent.get("marketplace", 0.0), 4),
            }
        )
    return results
