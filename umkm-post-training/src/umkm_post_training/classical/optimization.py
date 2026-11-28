"""Classical optimization algorithms for UMKM capital allocation and decision thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from umkm_post_training.data.schema import coerce_umkm_numeric, normalize_placeholders


@dataclass(frozen=True)
class OptimizationResult:
    method: str
    sectors: list[str]
    optimal_weights: dict[str, float]
    expected_portfolio_roi: float
    portfolio_risk: float
    objective_value: float
    iterations: int
    converged: bool
    history: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_sector_statistics(df: pd.DataFrame, max_sectors: int = 8) -> pd.DataFrame:
    """Compute per-sector ROI (laba/aset) and volatility statistics from UMKM records."""
    clean_df, _ = normalize_placeholders(df)
    num_df = coerce_umkm_numeric(clean_df).dropna(subset=["jenis_usaha", "aset", "omset", "laba"]).copy()
    num_df = num_df[num_df["aset"] > 0]
    num_df["roi"] = (num_df["laba"] / num_df["aset"]).clip(-2.0, 5.0)

    grouped = (
        num_df.groupby("jenis_usaha", observed=True)["roi"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .sort_values("count", ascending=False)
        .head(max_sectors)
    )
    grouped["std"] = grouped["std"].fillna(0.5).clip(lower=0.05)
    return grouped.reset_index(drop=True)


def _project_simplex_box(weights: np.ndarray, lower: float = 0.0, upper: float = 0.45) -> np.ndarray:
    """Project weight vector onto bounded probability simplex sum(w)=1, lower<=w<=upper."""
    w = np.clip(weights, lower, upper)
    for _ in range(30):
        diff = 1.0 - float(np.sum(w))
        if abs(diff) < 1e-9:
            break
        free = (w < upper - 1e-12) if diff > 0 else (w > lower + 1e-12)
        if not np.any(free):
            w = w / np.sum(w)
            break
        w[free] += diff / float(np.sum(free))
        w = np.clip(w, lower, upper)
    return w / float(np.sum(w))


def optimize_sector_allocation_slsqp(
    sector_stats: pd.DataFrame,
    risk_aversion: float = 0.5,
    max_sector_weight: float = 0.45,
) -> OptimizationResult:
    """Solve constrained Markowitz-style UMKM capital allocation via SciPy SLSQP."""
    sectors = sector_stats["jenis_usaha"].astype(str).tolist()
    mu = sector_stats["mean"].to_numpy(dtype=float)
    sigma = sector_stats["std"].to_numpy(dtype=float)
    n = len(sectors)
    if n == 0:
        raise ValueError("sector_stats cannot be empty.")

    upper = max(max_sector_weight, 1.0 / n + 0.05)
    history: list[float] = []

    def objective(w: np.ndarray) -> float:
        ret = float(np.dot(w, mu))
        var = float(np.sum((w * sigma) ** 2))
        val = -(ret - risk_aversion * var)
        history.append(val)
        return val

    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, upper) for _ in range(n)]
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 200})

    w_opt = _project_simplex_box(res.x, lower=0.0, upper=upper)
    roi = float(np.dot(w_opt, mu))
    risk = float(np.sqrt(np.sum((w_opt * sigma) ** 2)))
    return OptimizationResult(
        method="SLSQP",
        sectors=sectors,
        optimal_weights={s: round(float(w), 4) for s, w in zip(sectors, w_opt)},
        expected_portfolio_roi=round(roi, 4),
        portfolio_risk=round(risk, 4),
        objective_value=round(float(res.fun), 6),
        iterations=int(res.nit),
        converged=bool(res.success),
        history=[round(float(h), 6) for h in history[:200]],
    )


def optimize_sector_allocation_pgd(
    sector_stats: pd.DataFrame,
    risk_aversion: float = 0.5,
    max_sector_weight: float = 0.45,
    learning_rate: float = 0.05,
    max_iters: int = 120,
) -> OptimizationResult:
    """Solve constrained UMKM capital allocation via Projected Gradient Descent (PGD)."""
    sectors = sector_stats["jenis_usaha"].astype(str).tolist()
    mu = sector_stats["mean"].to_numpy(dtype=float)
    sigma = sector_stats["std"].to_numpy(dtype=float)
    n = len(sectors)
    if n == 0:
        raise ValueError("sector_stats cannot be empty.")

    upper = max(max_sector_weight, 1.0 / n + 0.05)
    w = np.full(n, 1.0 / n, dtype=float)
    history: list[float] = []

    for _ in range(max_iters):
        obj = -(float(np.dot(w, mu)) - risk_aversion * float(np.sum((w * sigma) ** 2)))
        history.append(round(obj, 6))
        grad = -mu + 2.0 * risk_aversion * (sigma**2) * w
        w_next = _project_simplex_box(w - learning_rate * grad, lower=0.0, upper=upper)
        if np.linalg.norm(w_next - w) < 1e-7:
            w = w_next
            break
        w = w_next

    roi = float(np.dot(w, mu))
    risk = float(np.sqrt(np.sum((w * sigma) ** 2)))
    final_obj = -(roi - risk_aversion * (risk**2))
    return OptimizationResult(
        method="ProjectedGradientDescent",
        sectors=sectors,
        optimal_weights={s: round(float(val), 4) for s, val in zip(sectors, w)},
        expected_portfolio_roi=round(roi, 4),
        portfolio_risk=round(risk, 4),
        objective_value=round(final_obj, 6),
        iterations=len(history),
        converged=True,
        history=history,
    )


def optimize_margin_threshold_grid(
    y_true_binary: np.ndarray,
    margins: np.ndarray,
    grid_points: int = 50,
) -> dict[str, Any]:
    """Classical coordinate grid search for profit-margin classification cutoff maximizing F1."""
    if len(y_true_binary) == 0:
        raise ValueError("Empty input array.")
    candidates = np.linspace(float(np.min(margins)), float(np.max(margins)), grid_points)
    best_thresh = 0.0
    best_f1 = -1.0

    for th in candidates:
        preds = (margins >= th).astype(int)
        tp = int(np.sum((preds == 1) & (y_true_binary == 1)))
        fp = int(np.sum((preds == 1) & (y_true_binary == 0)))
        fn = int(np.sum((preds == 0) & (y_true_binary == 1)))
        denom = (2 * tp + fp + fn)
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(th)

    return {"best_margin_threshold": round(best_thresh, 4), "best_f1": round(best_f1, 4)}
