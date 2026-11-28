"""Tests for entity-aware splitting, data leakage prevention, and recursive dataset versioning."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from umkm_post_training.datasets.splitting import entity_aware_split, verify_zero_leakage
from umkm_post_training.recursive.correction_generation import apply_human_review_decisions, generate_corrective_pairs
from umkm_post_training.recursive.error_analysis import analyze_error_taxonomy
from umkm_post_training.recursive.failure_detection import (
    TRAP_HIGH_REVENUE_EXTREME_LOSS,
    detect_dataframe_logic_traps,
)
from umkm_post_training.recursive.versioning import export_versioned_corrections


def test_entity_aware_split_prevents_unknown_grouping(sample_umkm_df: pd.DataFrame) -> None:
    split = entity_aware_split(sample_umkm_df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    # 2 rows had id_umkm == "unknown" -> excluded from split so they never leak or group together
    assert split.summary["excluded_missing_entity_rows"] == 2
    assert split.summary["total_eligible_rows"] == 5
    assert split.summary["leakage_checks"] == {"train_test_overlap": 0, "train_val_overlap": 0, "val_test_overlap": 0}


def test_verify_zero_leakage_catches_overlap() -> None:
    df_a = pd.DataFrame([{"id_umkm": "1"}, {"id_umkm": "2"}])
    df_b = pd.DataFrame([{"id_umkm": "2"}, {"id_umkm": "3"}])
    with pytest.raises(AssertionError, match="leakage"):
        verify_zero_leakage(df_a, df_b)


def test_recursive_trap_detection_fixes_dead_branch_and_versions(tmp_path: Path, sample_umkm_df: pd.DataFrame) -> None:
    findings = detect_dataframe_logic_traps(sample_umkm_df)
    categories = [f["primary_category"] for f in findings]
    # Dead branch from legacy notebook (high revenue + extreme loss) is now actually reachable
    assert TRAP_HIGH_REVENUE_EXTREME_LOSS in categories

    taxonomy = analyze_error_taxonomy(findings, total_scanned=len(sample_umkm_df))
    assert taxonomy["total_flagged_records"] == len(findings)

    pairs = generate_corrective_pairs(findings)
    assert all(p["metadata"]["review_status"] == "pending_human_review" for p in pairs)
    reviewed = apply_human_review_decisions(pairs, approved_ids={findings[0]["id_umkm"]})
    assert reviewed[0]["metadata"]["review_status"] == "approved_by_human"

    v1 = export_versioned_corrections(reviewed, tmp_path / "rec", version_tag="v1", taxonomy_summary=taxonomy)
    v2 = export_versioned_corrections(reviewed, tmp_path / "rec", version_tag="v2", parent_version="v1", taxonomy_summary=taxonomy)
    assert v1["version_tag"] == "v1"
    assert v2["parent_version"] == "v1"

    manifest = json.loads((tmp_path / "rec" / "recursive_versions_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["versions"]) == 2
    with pytest.raises(FileExistsError):
        export_versioned_corrections(reviewed, tmp_path / "rec", version_tag="v2")
