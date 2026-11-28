"""Tests for dataset discovery, loading, manifest creation, SFT & DPO dataset builders."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from umkm_post_training.data.discovery import discover_research_files
from umkm_post_training.data.loaders import load_tabular_or_text
from umkm_post_training.data.manifest import build_dataset_entry, build_dataset_manifest, save_manifest
from umkm_post_training.data.provenance import ProvenanceTier, build_provenance_record
from umkm_post_training.datasets.preference import build_dpo_preferences, export_preference_datasets, validate_preference_pairs
from umkm_post_training.datasets.sft import export_multilingual_sft, validate_sft_records
from umkm_post_training.datasets.splitting import entity_aware_split
from umkm_post_training.datasets.tokenization import audit_token_lengths, load_tokenizer_or_fallback


def test_discovery_and_loaders_all_formats(tmp_path: Path, sample_umkm_df: pd.DataFrame) -> None:
    csv_p = tmp_path / "sample.csv"
    xlsx_p = tmp_path / "sample.xlsx"
    jsonl_p = tmp_path / "sample.jsonl"
    txt_p = tmp_path / "notes.txt"

    sample_umkm_df.to_csv(csv_p, index=False)
    sample_umkm_df.to_excel(xlsx_p, index=False)
    sample_umkm_df.to_json(jsonl_p, orient="records", lines=True)
    txt_p.write_text("umkm notes", encoding="utf-8")

    discovered = discover_research_files(tmp_path)
    assert len(discovered) == 4
    assert isinstance(load_tabular_or_text(csv_p), pd.DataFrame)
    assert isinstance(load_tabular_or_text(xlsx_p), pd.DataFrame)
    assert isinstance(load_tabular_or_text(jsonl_p), pd.DataFrame)
    assert load_tabular_or_text(txt_p) == "umkm notes"


def test_manifest_creation_records_actual_rows_and_hash(tmp_path: Path, sample_umkm_df: pd.DataFrame) -> None:
    csv_p = tmp_path / "umkm.csv"
    sample_umkm_df.to_csv(csv_p, index=False)
    discovered = discover_research_files(tmp_path)
    entry = build_dataset_entry(
        source_id="primary",
        file_path=csv_p,
        df=sample_umkm_df,
        dataset_version="v2.0",
        provenance=build_provenance_record("primary", ProvenanceTier.RAW_TABULAR, str(csv_p)),
    )
    manifest = build_dataset_manifest({"primary": entry}, discovered, data_root=str(tmp_path))
    out_p = save_manifest(manifest, tmp_path / "manifest.json")
    loaded = json.loads(out_p.read_text(encoding="utf-8"))
    assert loaded["datasets"]["primary"]["actual_row_count"] == len(sample_umkm_df)
    assert len(loaded["datasets"]["primary"]["content_sha256"]) == 64


def test_multilingual_sft_fixes_ud_ud_and_loss_contradiction(tmp_path: Path, sample_umkm_df: pd.DataFrame) -> None:
    split = entity_aware_split(sample_umkm_df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    summary = export_multilingual_sft(split.train_df, output_root=tmp_path, max_samples_per_language=50)
    assert set(summary.keys()) == {"indonesia", "english", "sunda", "jawa"}

    for lang, info in summary.items():
        records = [json.loads(line) for line in Path(info["file_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        assert validate_sft_records(records, expected_language=lang)["valid"] is True
        for rec in records:
            assert "UD. UD." not in rec["output"]
            if rec["metadata"]["financial_category"] == "loss":
                assert "sehat" not in rec["output"].lower()
                assert "satisfies stable growth" not in rec["output"].lower()

    encode_fn, mode = load_tokenizer_or_fallback("nonexistent/offline-test-tok", local_files_only=True)
    assert mode == "offline_char_approx"
    tok_stats = audit_token_lengths(records, encode_fn=encode_fn, max_seq_length=512, measurement_mode=mode)
    assert tok_stats["sample_count"] == len(records)
    assert tok_stats["max_length"] <= 512


def test_preference_pairs_separate_provenance(tmp_path: Path, sample_umkm_df: pd.DataFrame) -> None:
    human_rec = [
        {
            "prompt": "Prompt human 1",
            "chosen": "Accurate human response.",
            "rejected": "Wrong response.",
            "metadata": {"provenance_tier": "human_generated", "human_validated": True},
        }
    ]
    human_list, synth_list = build_dpo_preferences(sample_umkm_df, max_synthetic_pairs=10, human_records=human_rec)
    assert len(human_list) == 1
    assert all(p["metadata"]["human_validated"] is False for p in synth_list)
    assert validate_preference_pairs(human_list + synth_list)["human_validated_pairs"] == 1

    manifest = export_preference_datasets(sample_umkm_df, data_root=tmp_path, output_root=tmp_path, max_synthetic_pairs=5)
    assert Path(manifest["files"]["human_preferences"]["path"]).is_file()
    assert Path(manifest["files"]["synthetic_preferences"]["path"]).is_file()
