"""Shannon entropy, conditional entropy, mutual information, and KL divergence metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def shannon_entropy(values: pd.Series | np.ndarray | list[Any], base: float = 2.0) -> float:
    """Compute exact Shannon entropy H(X) = -sum(p_i * log_base(p_i))."""
    s = pd.Series(values).dropna()
    if len(s) == 0:
        return 0.0
    probs = s.value_counts(normalize=True).to_numpy(dtype=float)
    probs = probs[probs > 0]
    ent = -np.sum(probs * (np.log(probs) / np.log(base)))
    return float(max(0.0, ent))


def normalized_shannon_entropy(values: pd.Series | np.ndarray | list[Any]) -> float:
    """Return Shannon entropy normalized to [0, 1] by log2(|alphabet|)."""
    s = pd.Series(values).dropna()
    k = int(s.nunique())
    if k <= 1:
        return 0.0
    return float(min(1.0, shannon_entropy(s, base=2.0) / np.log2(k)))


def differential_binned_entropy(series: pd.Series, bins: int = 16, base: float = 2.0) -> float:
    """Compute discrete binned Shannon entropy for a continuous numeric column."""
    num = pd.to_numeric(series, errors="coerce").dropna()
    if len(num) == 0 or num.nunique() <= 1:
        return 0.0
    hist, _ = np.histogram(num.to_numpy(dtype=float), bins=bins)
    probs = hist[hist > 0] / float(np.sum(hist))
    ent = -np.sum(probs * (np.log(probs) / np.log(base)))
    return float(max(0.0, ent))


def conditional_entropy(x: pd.Series, y: pd.Series, base: float = 2.0) -> float:
    """Compute H(Y | X) = sum_x P(x) H(Y | X=x)."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if df.empty:
        return 0.0
    total = float(len(df))
    h_cond = 0.0
    for _, grp in df.groupby("x", observed=True):
        h_cond += (len(grp) / total) * shannon_entropy(grp["y"], base=base)
    return float(max(0.0, h_cond))


def mutual_information(x: pd.Series, y: pd.Series, base: float = 2.0) -> float:
    """Compute mutual information I(X; Y) = H(Y) - H(Y | X) in bits."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if df.empty:
        return 0.0
    mi = shannon_entropy(df["y"], base=base) - conditional_entropy(df["x"], df["y"], base=base)
    return float(max(0.0, mi))


def kl_divergence(
    p_values: pd.Series | np.ndarray,
    q_values: pd.Series | np.ndarray,
    bins: int = 20,
    eps: float = 1e-9,
) -> float:
    """Compute smoothed discrete KL divergence D_KL(P || Q) in bits."""
    p_arr = pd.to_numeric(pd.Series(p_values), errors="coerce").dropna().to_numpy(dtype=float)
    q_arr = pd.to_numeric(pd.Series(q_values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(p_arr) == 0 or len(q_arr) == 0:
        return 0.0

    low = float(min(np.min(p_arr), np.min(q_arr)))
    high = float(max(np.max(p_arr), np.max(q_arr)))
    if np.isclose(low, high):
        return 0.0

    edges = np.linspace(low, high, bins + 1)
    p_hist, _ = np.histogram(p_arr, bins=edges)
    q_hist, _ = np.histogram(q_arr, bins=edges)

    p_prob = (p_hist + eps) / float(np.sum(p_hist) + bins * eps)
    q_prob = (q_hist + eps) / float(np.sum(q_hist) + bins * eps)
    return float(max(0.0, np.sum(p_prob * np.log2(p_prob / q_prob))))


def compute_feature_entropy_profile(
    df: pd.DataFrame,
    target_col: str = "healthy_profit",
    categorical_cols: list[str] | None = None,
    numeric_cols: list[str] | None = None,
    bins: int = 16,
) -> list[dict[str, Any]]:
    """Compute Shannon entropy and mutual information against target across UMKM features."""
    cat_cols = categorical_cols or ["jenis_usaha", "marketplace", "status_legalitas"]
    num_cols = numeric_cols or ["omset", "aset", "biaya_karyawan", "jumlah_pelanggan"]

    target = df[target_col] if target_col in df.columns else pd.Series(dtype=float)
    profile: list[dict[str, Any]] = []

    for col in cat_cols:
        if col not in df.columns:
            continue
        ent = shannon_entropy(df[col])
        norm_ent = normalized_shannon_entropy(df[col])
        mi = mutual_information(df[col].astype(str), target) if not target.empty else 0.0
        profile.append(
            {
                "feature": col,
                "kind": "categorical",
                "shannon_entropy_bits": round(ent, 4),
                "normalized_entropy": round(norm_ent, 4),
                "mutual_information_bits": round(mi, 4),
            }
        )

    for col in num_cols:
        if col not in df.columns:
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        ent = differential_binned_entropy(num, bins=bins)
        try:
            binned = pd.qcut(num.dropna(), q=min(8, max(2, int(num.dropna().nunique()))), duplicates="drop").astype(str)
            mi = mutual_information(binned, target.loc[binned.index]) if not target.empty else 0.0
        except Exception:
            mi = 0.0
        profile.append(
            {
                "feature": col,
                "kind": "numeric_binned",
                "shannon_entropy_bits": round(ent, 4),
                "normalized_entropy": round(min(1.0, ent / np.log2(bins)), 4),
                "mutual_information_bits": round(mi, 4),
            }
        )
    return profile
