"""Entity-aware train/val/test splitting with strict zero-leakage guarantees."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from umkm_post_training.data.schema import normalize_placeholders


@dataclass
class DatasetSplit:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    summary: dict[str, Any]


def verify_zero_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    entity_col: str = "id_umkm",
) -> dict[str, int]:
    """Assert zero entity overlap across splits and raise AssertionError if leakage exists."""
    train_ids = set(train_df[entity_col].dropna().astype(str))
    test_ids = set(test_df[entity_col].dropna().astype(str))
    val_ids = set(val_df[entity_col].dropna().astype(str)) if val_df is not None and not val_df.empty else set()

    train_test_overlap = train_ids & test_ids
    train_val_overlap = train_ids & val_ids
    val_test_overlap = val_ids & test_ids

    if train_test_overlap or train_val_overlap or val_test_overlap:
        raise AssertionError(
            "Entity-level data leakage detected! "
            f"train∩test={len(train_test_overlap)}, "
            f"train∩val={len(train_val_overlap)}, "
            f"val∩test={len(val_test_overlap)}"
        )

    return {
        "train_test_overlap": 0,
        "train_val_overlap": 0,
        "val_test_overlap": 0,
    }


def entity_aware_split(
    df: pd.DataFrame,
    entity_col: str = "id_umkm",
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> DatasetSplit:
    """Split DataFrame by unique non-placeholder entity ID without leakage."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    clean_df, placeholder_counts = normalize_placeholders(df, columns=[entity_col])
    excluded_missing_entity = int(clean_df[entity_col].isna().sum())
    eligible = clean_df.dropna(subset=[entity_col]).copy()
    eligible[entity_col] = eligible[entity_col].astype(str).str.strip()

    unique_entities = np.array(sorted(eligible[entity_col].unique()), dtype=object)
    if len(unique_entities) < 3:
        raise ValueError(f"Insufficient unique entities ({len(unique_entities)}) for splitting.")

    rng = np.random.default_rng(seed)
    rng.shuffle(unique_entities)

    n_total = len(unique_entities)
    n_train = max(1, int(train_ratio * n_total))
    n_val = int(val_ratio * n_total)
    if val_ratio > 0 and n_val == 0 and n_total >= 3:
        n_val = 1
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - n_val - 1)

    train_entities = set(unique_entities[:n_train])
    val_entities = set(unique_entities[n_train : n_train + n_val])
    test_entities = set(unique_entities[n_train + n_val :])

    train_df = eligible[eligible[entity_col].isin(train_entities)].copy().reset_index(drop=True)
    val_df = eligible[eligible[entity_col].isin(val_entities)].copy().reset_index(drop=True)
    test_df = eligible[eligible[entity_col].isin(test_entities)].copy().reset_index(drop=True)

    leakage = verify_zero_leakage(train_df, test_df, val_df=val_df, entity_col=entity_col)
    summary = {
        "seed": seed,
        "entity_col": entity_col,
        "placeholder_normalized_in_entity_col": placeholder_counts.get(entity_col, 0),
        "excluded_missing_entity_rows": excluded_missing_entity,
        "total_eligible_rows": int(len(eligible)),
        "unique_entities_total": int(n_total),
        "train_rows": int(len(train_df)),
        "train_entities": len(train_entities),
        "val_rows": int(len(val_df)),
        "val_entities": len(val_entities),
        "test_rows": int(len(test_df)),
        "test_entities": len(test_entities),
        "leakage_checks": leakage,
    }
    return DatasetSplit(train_df=train_df, val_df=val_df, test_df=test_df, summary=summary)
