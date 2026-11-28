"""Classical ML (scikit-learn, XGBoost) and Deep Learning (PyTorch, TensorFlow) models."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from umkm_post_training.data.schema import coerce_umkm_numeric, normalize_placeholders
from umkm_post_training.fusion.data_fusion import fuse_umkm_sources
from umkm_post_training.fusion.noise import (
    inject_categorical_dropout_noise,
    inject_gaussian_numeric_noise,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
logger = logging.getLogger(__name__)

NUMERIC_FEATURE_COLS: list[str] = [
    "tenaga_kerja_perempuan",
    "tenaga_kerja_laki_laki",
    "aset",
    "omset",
    "kapasitas_produksi",
    "tahun_berdiri",
    "jumlah_pelanggan",
    "missing_field_count",
    "total_workers",
    "female_worker_ratio",
    "asset_turnover_ratio",
    "revenue_per_worker",
    "revenue_per_customer",
    "pondok_tx_count",
    "pondok_avg_ticket",
    "promo_tx_count",
    "promo_avg_discount_rate",
    "promo_avg_net_sales",
    "sector_median_omset_prior",
]

CATEGORICAL_FEATURE_COLS: list[str] = [
    "jenis_usaha",
    "marketplace",
    "status_legalitas",
]


class UMKMTabularMLP(nn.Module):
    """Lightweight PyTorch MLP for UMKM tabular financial classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _derive_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Derive binary target healthy_profit (laba > 0 and omset > 0) and drop rows without target."""
    clean_df, _ = normalize_placeholders(df)
    num_df = coerce_umkm_numeric(clean_df)
    eligible = num_df.dropna(subset=["omset", "laba"]).copy().reset_index(drop=True)
    y = ((eligible["laba"] > 0) & (eligible["omset"] > 0)).astype(int).to_numpy()
    return eligible, y


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Create leak-free preprocessing pipeline (median impute + missing indicator + scale + OHE)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURE_COLS),
            ("cat", categorical_pipe, CATEGORICAL_FEATURE_COLS),
        ],
        remainder="drop",
    )


def _to_sklearn_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Convert nullable pandas StringDtype/Int64/Float64 columns to numpy-safe float64/object."""
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURE_COLS:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in CATEGORICAL_FEATURE_COLS:
        s = df[col].astype("object")
        out[col] = s.where(pd.notna(s), np.nan)
    return out


def prepare_ml_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    supporting_dfs: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Apply strict featurization ordering: derive targets on fixed splits, fuse priors from train only, fit transform on train only."""
    tr_raw, y_train = _derive_target(train_df)
    va_raw, y_val = _derive_target(val_df)
    te_raw, y_test = _derive_target(test_df)

    # Fuse supporting data with sector priors fit STRICTLY on tr_raw
    tr_fused = _to_sklearn_frame(fuse_umkm_sources(tr_raw, supporting_dfs, fit_priors_on_df=tr_raw))
    va_fused = _to_sklearn_frame(fuse_umkm_sources(va_raw, supporting_dfs, fit_priors_on_df=tr_raw))
    te_fused = _to_sklearn_frame(fuse_umkm_sources(te_raw, supporting_dfs, fit_priors_on_df=tr_raw))

    feature_cols = NUMERIC_FEATURE_COLS + CATEGORICAL_FEATURE_COLS
    preprocessor = build_preprocessing_pipeline()
    X_train = preprocessor.fit_transform(tr_fused[feature_cols]).astype(np.float32)
    X_val = preprocessor.transform(va_fused[feature_cols]).astype(np.float32)
    X_test = preprocessor.transform(te_fused[feature_cols]).astype(np.float32)

    return {
        "preprocessor": preprocessor,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "test_raw": te_raw,
    }


def _bootstrap_f1_ci(y_true: np.ndarray, y_pred: np.ndarray, seed: int = 42, iters: int = 300) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(iters, dtype=float)
    for i in range(iters):
        idx = rng.integers(0, n, size=n)
        scores[i] = f1_score(y_true[idx], y_pred[idx], zero_division=0)
    low, high = np.percentile(scores, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true)) > 1
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_ci_95": _bootstrap_f1_ci(y_true, y_pred),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both_classes else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both_classes else 0.0,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def _train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 12,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[UMKMTabularMLP, dict[str, list[float]]]:
    torch.manual_seed(seed)
    model = UMKMTabularMLP(input_dim=X_train.shape[1])

    pos = max(1, int(np.sum(y_train == 1)))
    neg = max(1, int(np.sum(y_train == 0)))
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=min(batch_size, max(8, len(X_train))),
        shuffle=True,
        drop_last=False,
    )
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val.astype(np.float32))

    history = {"train_loss": [], "val_loss": []}
    for _ in range(epochs):
        model.train()
        batch_losses: list[float] = []
        for xb, yb in train_loader:
            if len(xb) < 2:
                continue
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_val_t), y_val_t).item())
        history["train_loss"].append(round(float(np.mean(batch_losses or [val_loss])), 4))
        history["val_loss"].append(round(val_loss, 4))

    return model, history


def _predict_pytorch_proba(model: UMKMTabularMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X))).cpu().numpy()
    return probs


def _train_tensorflow_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 12,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[Any, dict[str, list[float]]]:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=(X_train.shape[1],))
    x = tf.keras.layers.Dense(64, activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    pos = max(1, int(np.sum(y_train == 1)))
    neg = max(1, int(np.sum(y_train == 0)))
    total = pos + neg
    class_weight = {0: total / (2.0 * neg), 1: total / (2.0 * pos)}

    hist = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=min(batch_size, max(8, len(X_train))),
        class_weight=class_weight,
        verbose=0,
    )
    history = {
        "train_loss": [round(float(v), 4) for v in hist.history["loss"]],
        "val_loss": [round(float(v), 4) for v in hist.history["val_loss"]],
    }
    return model, history


def evaluate_noise_robustness(
    models: dict[str, Any],
    preprocessor: ColumnTransformer,
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    y_test: np.ndarray,
    supporting_dfs: dict[str, pd.DataFrame],
    noise_levels: list[float] | None = None,
    seed: int = 42,
) -> dict[str, list[dict[str, float]]]:
    """Evaluate degradation of trained models when test features encounter Gaussian + dropout noise."""
    levels = noise_levels or [0.0, 0.05, 0.10, 0.20, 0.30]
    feature_cols = NUMERIC_FEATURE_COLS + CATEGORICAL_FEATURE_COLS
    robustness: dict[str, list[dict[str, float]]] = {name: [] for name in models}

    for lvl in levels:
        noisy_test = inject_gaussian_numeric_noise(
            test_raw,
            ["omset", "aset", "kapasitas_produksi", "jumlah_pelanggan"],
            noise_std_ratio=lvl,
            seed=seed,
        )
        noisy_test = inject_categorical_dropout_noise(
            noisy_test,
            ["jenis_usaha", "marketplace", "status_legalitas"],
            dropout_rate=lvl * 0.5,
            seed=seed + 2,
        )
        fused_noisy = _to_sklearn_frame(fuse_umkm_sources(noisy_test, supporting_dfs, fit_priors_on_df=train_raw))
        X_noisy = preprocessor.transform(fused_noisy[feature_cols]).astype(np.float32)

        for name, mdl in models.items():
            if name == "PyTorch_MLP":
                prob = _predict_pytorch_proba(mdl, X_noisy)
            elif name == "TensorFlow_MLP":
                prob = mdl.predict(X_noisy, verbose=0).reshape(-1)
            else:
                prob = mdl.predict_proba(X_noisy)[:, 1]
            pred = (prob >= 0.5).astype(int)
            robustness[name].append(
                {
                    "noise_level": lvl,
                    "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                }
            )
    return robustness


def run_ml_dl_benchmark(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    supporting_dfs: dict[str, pd.DataFrame],
    epochs: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and compare Dummy, LogisticRegression, RandomForest, XGBoost, PyTorch MLP, and TensorFlow MLP."""
    from xgboost import XGBClassifier

    data = prepare_ml_datasets(train_df, val_df, test_df, supporting_dfs)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any] = {}

    sklearn_specs: dict[str, Any] = {
        "DummyMajority": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=10, class_weight="balanced", random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
        ),
    }

    for name, clf in sklearn_specs.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)
        probs = clf.predict_proba(X_test)[:, 1]
        metrics = _compute_metrics(y_test, probs)
        metrics["train_seconds"] = train_sec
        results[name] = metrics
        if name != "DummyMajority":
            trained_models[name] = clf

    # PyTorch MLP
    t0 = time.perf_counter()
    pt_model, pt_hist = _train_pytorch_mlp(X_train, y_train, X_val, y_val, epochs=epochs, seed=seed)
    pt_sec = round(time.perf_counter() - t0, 3)
    pt_probs = _predict_pytorch_proba(pt_model, X_test)
    results["PyTorch_MLP"] = {**_compute_metrics(y_test, pt_probs), "train_seconds": pt_sec}
    trained_models["PyTorch_MLP"] = pt_model

    # TensorFlow / Keras MLP (gracefully marks BLOCKED if local TF install has conflicts)
    blocked_models: dict[str, str] = {}
    tf_hist: dict[str, list[float]] = {}
    try:
        t0 = time.perf_counter()
        tf_model, tf_hist = _train_tensorflow_mlp(X_train, y_train, X_val, y_val, epochs=epochs, seed=seed)
        tf_sec = round(time.perf_counter() - t0, 3)
        tf_probs = tf_model.predict(X_test, verbose=0).reshape(-1)
        results["TensorFlow_MLP"] = {**_compute_metrics(y_test, tf_probs), "train_seconds": tf_sec}
        trained_models["TensorFlow_MLP"] = tf_model
    except Exception as exc:
        logger.warning("TensorFlow_MLP unavailable in current Python environment: %s", exc)
        blocked_models["TensorFlow_MLP"] = str(exc)

    tr_clean, _ = _derive_target(train_df)
    noise_robustness = evaluate_noise_robustness(
        models=trained_models,
        preprocessor=data["preprocessor"],
        train_raw=tr_clean,
        test_raw=data["test_raw"],
        y_test=y_test,
        supporting_dfs=supporting_dfs,
        seed=seed,
    )

    best_model = max(
        (k for k in results if k != "DummyMajority"),
        key=lambda k: results[k]["f1"],
    )

    dl_histories = {"PyTorch_MLP": pt_hist}
    if tf_hist:
        dl_histories["TensorFlow_MLP"] = tf_hist

    return {
        "dataset_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
            "positive_rate_test": round(float(np.mean(y_test)), 4),
            "feature_dim_after_encoding": int(X_train.shape[1]),
        },
        "models": results,
        "blocked_models": blocked_models,
        "best_model_by_f1": best_model,
        "dl_training_histories": dl_histories,
        "noise_robustness": noise_robustness,
    }
