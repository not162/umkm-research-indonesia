"""Dataset provenance tracking and source-immutability checksum verification."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Any


class ProvenanceTier(str, Enum):
    """Explicit separation between human, reviewed synthetic, model-generated, and raw sources."""

    RAW_TABULAR = "raw_tabular"
    HUMAN_GENERATED = "human_generated"
    HUMAN_REVIEWED_SYNTHETIC = "human_reviewed_synthetic"
    MODEL_GENERATED = "model_generated"
    PROGRAMMATIC_RULE_BASED = "programmatic_rule_based"


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file without loading it fully into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_provenance_record(
    source_id: str,
    tier: ProvenanceTier | str,
    source_path: str,
    notes: str = "",
    human_validated: bool = False,
) -> dict[str, Any]:
    """Create a standardized provenance metadata record."""
    tier_val = tier.value if isinstance(tier, ProvenanceTier) else str(tier)
    return {
        "source_id": source_id,
        "provenance_tier": tier_val,
        "source_path": source_path,
        "human_validated": bool(human_validated),
        "notes": notes,
    }


def verify_immutability(backup_manifest_path: Path) -> dict[str, Any]:
    """Verify source files still match their SHA-256 hashes recorded at backup time."""
    if not backup_manifest_path.is_file():
        return {"verified": False, "error": f"Manifest not found: {backup_manifest_path}", "mismatches": []}

    manifest = json.loads(backup_manifest_path.read_text(encoding="utf-8"))
    source_root = Path(manifest["source_root"])
    mismatches: list[dict[str, str]] = []
    checked = 0

    for item in manifest.get("immutable_source_checksums", []):
        target = source_root / item["relative_path"]
        if not target.is_file():
            mismatches.append({"file": item["relative_path"], "reason": "missing"})
            continue
        actual_hash = compute_sha256(target)
        checked += 1
        if actual_hash != item["sha256"]:
            mismatches.append(
                {"file": item["relative_path"], "reason": "hash_mismatch", "expected": item["sha256"], "actual": actual_hash}
            )

    return {
        "verified": len(mismatches) == 0 and checked > 0,
        "checked_count": checked,
        "mismatches": mismatches,
    }
