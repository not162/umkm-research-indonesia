"""Dataset manifest construction and serialization (Phase 1 Sprint 1.5)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from umkm_post_training.data.discovery import DiscoveredFile
from umkm_post_training.data.provenance import compute_sha256


def build_dataset_entry(
    source_id: str,
    file_path: Path | str,
    df: pd.DataFrame,
    dataset_version: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Construct a manifest entry for a single loaded dataset with verified row count & hash."""
    path_obj = Path(file_path) if not str(file_path).startswith("gspread://") else None
    file_format = path_obj.suffix.lstrip(".").lower() if path_obj else "gsheet"
    content_hash = compute_sha256(path_obj) if path_obj and path_obj.is_file() else None

    return {
        "source_id": source_id,
        "file_path": str(file_path),
        "file_format": file_format,
        "actual_row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "schema": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "dataset_version": dataset_version,
        "provenance": provenance,
        "content_sha256": content_hash,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_dataset_manifest(
    dataset_entries: dict[str, dict[str, Any]],
    discovered_files: list[DiscoveredFile],
    manifest_version: str = "2.0.0",
    data_root: str = "",
) -> dict[str, Any]:
    """Build the unified read-only data manifest."""
    return {
        "manifest_version": manifest_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": data_root,
        "discovered_file_count": len(discovered_files),
        "discovered_files": [f.to_dict() for f in discovered_files],
        "datasets": dataset_entries,
    }


def save_manifest(manifest: dict[str, Any], output_path: Path) -> Path:
    """Persist manifest JSON cleanly to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
