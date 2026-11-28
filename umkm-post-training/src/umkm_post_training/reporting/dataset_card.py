"""Truthful Dataset Card generator grounded in actual manifests and quality audits."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def generate_dataset_card(
    output_path: Path,
    manifest_path: Path | None = None,
    quality_report_path: Path | None = None,
    split_summary_path: Path | None = None,
    sft_summary_path: Path | None = None,
    preference_manifest_path: Path | None = None,
    recursive_manifest_path: Path | None = None,
) -> Path:
    """Render Dataset Card markdown from verified Phase 1-6 pipeline outputs."""
    manifest = _read_json(manifest_path)
    quality = _read_json(quality_report_path)
    split = _read_json(split_summary_path)
    sft = _read_json(sft_summary_path)
    pref = _read_json(preference_manifest_path)
    rec = _read_json(recursive_manifest_path)

    lines = [
        "# Dataset Card: UMKM Post-Training & Alignment Dataset (v2.0)",
        "",
        f"- **Generated At (UTC)**: {datetime.now(timezone.utc).isoformat()}",
        "- **Languages**: Indonesian (`id`), English (`en`), Sundanese (`su`), Javanese (`jv`)",
        "- **Source Policy**: Original raw datasets remain immutable and read-only.",
        "",
    ]

    if manifest:
        lines.append("## Phase 1 — Verified Source Datasets")
        lines.append("| Source ID | Format | Actual Rows | Columns |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for sid, info in manifest.get("datasets", {}).items():
            lines.append(f"| `{sid}` | {info.get('file_format')} | {info.get('actual_row_count')} | {info.get('column_count')} |")
        lines.append("")

    if quality:
        dups = quality.get("duplicates", {})
        anom = quality.get("accounting_anomalies", {}).get("anomaly_counts", {})
        lines.extend([
            "## Phase 2 — Data Quality & Anomaly Audit (No Naive Imputation)",
            f"- **Rows Audited**: {quality.get('row_count')}",
            f"- **Placeholders Normalized (`unknown`/empty -> NaN)**: {quality.get('placeholder_normalized_counts')}",
            f"- **Missing Entity IDs (`id_umkm`)**: {dups.get('missing_entity_ids')}",
            f"- **Duplicate Non-Null Entity IDs**: {dups.get('duplicate_non_null_entity_ids')}",
            f"- **Negative `laba` Rows**: {anom.get('negative_laba')}",
            f"- **Zero/Negative `omset` with Positive `laba`**: {anom.get('zero_or_negative_omset_with_positive_laba')}",
            f"- **`biaya_karyawan > omset` with Positive `laba`**: {anom.get('biaya_karyawan_exceeds_omset_with_positive_laba')}",
            "",
        ])

    if split:
        lines.extend([
            "## Phase 4 — Entity-Aware Leakage-Free Splits",
            f"- **Seed**: `{split.get('seed')}` | **Entity Key**: `{split.get('entity_col')}`",
            f"- **Train**: {split.get('train_rows')} rows ({split.get('train_entities')} entities)",
            f"- **Validation**: {split.get('val_rows')} rows ({split.get('val_entities')} entities)",
            f"- **Test**: {split.get('test_rows')} rows ({split.get('test_entities')} entities)",
            f"- **Overlap Checks**: `{split.get('leakage_checks')}`",
            "",
        ])

    if sft:
        lines.append("## Multilingual SFT Subsets")
        lines.append("| Language | Samples | Human Validated | Category Breakdown |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for lang, info in sft.items():
            lines.append(
                f"| `{lang}` | {info.get('record_count')} | {info.get('human_validated')} | "
                f"`{info.get('category_distribution')}` |"
            )
        lines.append("")

    if pref:
        val = pref.get("validation", {})
        lines.extend([
            "## Phase 5 — DPO Preference Pairs (Provenance Separated)",
            f"- **Total Validated Pairs**: {val.get('total_pairs')}",
            f"- **Human-Validated Pairs**: {val.get('human_validated_pairs')}",
            f"- **Programmatic / Synthetic Pairs**: {val.get('non_human_pairs')}",
            "",
        ])

    if rec:
        lines.extend([
            "## Phase 6 — Recursive Corrective Datasets",
            f"- **Latest Version**: `{rec.get('latest_version')}`",
            f"- **Recorded Versions**: {len(rec.get('versions', []))}",
            "",
        ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
