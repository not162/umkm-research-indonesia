"""CPU unit tests for Classical Algorithms, Fusion, Shannon Entropy, Noise, and PyTorch/TF ML."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from umkm_post_training.classical.graph_search import (
    search_astar,
    search_bfs,
    search_dfs,
    search_dijkstra,
)
from umkm_post_training.classical.optimization import (
    compute_sector_statistics,
    optimize_margin_threshold_grid,
    optimize_sector_allocation_pgd,
    optimize_sector_allocation_slsqp,
)
from umkm_post_training.datasets.splitting import entity_aware_split
from umkm_post_training.fusion.data_fusion import fuse_umkm_sources
from umkm_post_training.fusion.entropy import (
    kl_divergence,
    mutual_information,
    shannon_entropy,
)
from umkm_post_training.fusion.noise import (
    evaluate_noise_entropy_curve,
    inject_categorical_dropout_noise,
    inject_gaussian_numeric_noise,
    inject_label_flip_noise,
)
from umkm_post_training.ml.tabular_models import run_ml_dl_benchmark


def test_shannon_entropy_and_mutual_information() -> None:
    assert shannon_entropy(["A", "A", "A"]) == 0.0
    assert shannon_entropy(["H", "T"]) == pytest.approx(1.0, abs=1e-6)

    x = pd.Series(["a", "a", "b", "b"])
    y = pd.Series([0, 0, 1, 1])
    assert mutual_information(x, y) == pytest.approx(1.0, abs=1e-6)
    assert kl_divergence(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(0.0, abs=1e-6)


def test_noise_injection_and_entropy_curve(sample_umkm_df: pd.DataFrame) -> None:
    noisy = inject_gaussian_numeric_noise(sample_umkm_df, ["omset", "aset"], noise_std_ratio=0.1, seed=42)
    assert not np.allclose(
        pd.to_numeric(sample_umkm_df["omset"]).to_numpy(),
        pd.to_numeric(noisy["omset"]).to_numpy(),
    )
    dropped = inject_categorical_dropout_noise(sample_umkm_df, ["marketplace"], dropout_rate=0.5, seed=42)
    assert dropped["marketplace"].isna().sum() >= 1

    flipped = inject_label_flip_noise(np.array([0, 0, 1, 1, 0, 1]), flip_rate=0.5, seed=42)
    assert set(flipped.tolist()).issubset({0, 1})

    curve = evaluate_noise_entropy_curve(sample_umkm_df, seed=42)
    assert len(curve) == 5
    assert curve[0]["noise_level"] == 0.0


def test_classical_optimization_and_graph_search(sample_umkm_df: pd.DataFrame) -> None:
    stats = compute_sector_statistics(sample_umkm_df)
    res_slsqp = optimize_sector_allocation_slsqp(stats)
    res_pgd = optimize_sector_allocation_pgd(stats)
    assert sum(res_slsqp.optimal_weights.values()) == pytest.approx(1.0, abs=1e-2)
    assert sum(res_pgd.optimal_weights.values()) == pytest.approx(1.0, abs=1e-2)

    th = optimize_margin_threshold_grid(np.array([0, 0, 1, 1]), np.array([-0.4, -0.1, 0.2, 0.5]))
    assert th["best_f1"] == 1.0

    graph = {
        "UMKM_Start": {"sector:A": 0.5, "sector:B": 0.2},
        "sector:A": {"outcome:High_Success": 0.5},
        "sector:B": {"channel:X": 0.1},
        "channel:X": {"outcome:High_Success": 0.1},
        "outcome:High_Success": {},
    }
    bfs = search_bfs(graph, "UMKM_Start", "outcome:High_Success")
    dfs = search_dfs(graph, "UMKM_Start", "outcome:High_Success")
    dij = search_dijkstra(graph, "UMKM_Start", "outcome:High_Success")
    ast = search_astar(graph, "UMKM_Start", "outcome:High_Success")

    assert bfs.found and len(bfs.path) == 3
    assert dfs.found
    assert dij.found and dij.total_cost == pytest.approx(0.4, abs=1e-6)
    assert ast.found and ast.total_cost == pytest.approx(0.4, abs=1e-6)


def test_fusion_and_ml_pytorch_tensorflow_end_to_end(sample_umkm_df: pd.DataFrame) -> None:
    # Replicate minimal synthetic set with 30 distinct entity IDs for clean split/train/test
    rows = []
    for idx in range(30):
        base = sample_umkm_df.iloc[idx % 5].to_dict()
        base["id_umkm"] = str(2000 + idx)
        rows.append(base)
    df_large = pd.DataFrame(rows)
    split = entity_aware_split(df_large, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)

    supporting = {
        "promosi_sales": pd.DataFrame(
            [
                {"transaction_id": "T1", "sales_channel": "Tokopedia", "discount_rate": 0.1, "net_sales": 20000},
                {"transaction_id": "T2", "sales_channel": "Shopee", "discount_rate": 0.15, "net_sales": 15000},
            ]
        )
    }
    fused = fuse_umkm_sources(split.train_df, supporting, fit_priors_on_df=split.train_df)
    assert "asset_turnover_ratio" in fused.columns
    assert "promo_avg_discount_rate" in fused.columns

    report = run_ml_dl_benchmark(
        train_df=split.train_df,
        val_df=split.val_df,
        test_df=split.test_df,
        supporting_dfs=supporting,
        epochs=2,
        seed=42,
    )
    assert {"DummyMajority", "LogisticRegression", "RandomForest", "XGBoost", "PyTorch_MLP"}.issubset(
        report["models"].keys()
    )
    assert "TensorFlow_MLP" in report["models"] or "TensorFlow_MLP" in report["blocked_models"]
    assert len(report["dl_training_histories"]["PyTorch_MLP"]["train_loss"]) == 2
    if "TensorFlow_MLP" in report["models"]:
        assert len(report["dl_training_histories"]["TensorFlow_MLP"]["train_loss"]) == 2
