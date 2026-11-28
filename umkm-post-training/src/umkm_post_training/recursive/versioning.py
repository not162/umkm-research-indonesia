"""Versioned dataset export and lineage tracking for recursive learning (Phase 6 Sprint 6.6)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from umkm_post_training.data.provenance import compute_sha256


def export_versioned_corrections(
    pairs: list[dict[str, Any]],
    output_dir: Path,
    version_tag: str = "v1",
    parent_version: str | None = None,
    taxonomy_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an immutable versioned recursive corrective dataset + version manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / f"umkm_recursive_corrected_{version_tag}.jsonl"
    if jsonl_path.exists():
        raise FileExistsError(
            f"Versioned recursive file already exists (immutable policy): {jsonl_path}. "
            "Increment version_tag (e.g., v2) instead of overwriting."
        )

    with jsonl_path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    review_counts: dict[str, int] = {}
    for pair in pairs:
        status = pair.get("metadata", {}).get("review_status", "pending_human_review")
        review_counts[status] = review_counts.get(status, 0) + 1

    manifest_path = output_dir / "recursive_versions_manifest.json"
    history: list[dict[str, Any]] = []
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        history = existing.get("versions", [])

    entry = {
        "version_tag": version_tag,
        "parent_version": parent_version,
        "file_path": str(jsonl_path),
        "record_count": len(pairs),
        "review_status_counts": review_counts,
        "taxonomy_summary": taxonomy_summary or {},
        "content_sha256": compute_sha256(jsonl_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    history.append(entry)
    manifest_path.write_text(
        json.dumps({"latest_version": version_tag, "versions": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return entry
