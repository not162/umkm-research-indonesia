"""Checkpoint persistence, state validation, and metadata roundtrip helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def save_checkpoint_metadata(
    checkpoint_dir: Path,
    step: int,
    epoch: float,
    metrics: dict[str, Any],
    config_snapshot: dict[str, Any],
    stage: str = "sft",
) -> Path:
    """Persist structured training checkpoint state metadata alongside adapter weights."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "step": int(step),
        "epoch": float(epoch),
        "metrics": metrics,
        "config_snapshot": config_snapshot,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    state_file = checkpoint_dir / "trainer_checkpoint_meta.json"
    state_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return state_file


def verify_checkpoint_integrity(checkpoint_dir: Path) -> dict[str, Any]:
    """Validate whether a checkpoint directory contains readable state metadata."""
    meta_file = checkpoint_dir / "trainer_checkpoint_meta.json"
    if not checkpoint_dir.is_dir():
        return {"valid": False, "reason": "directory_missing", "checkpoint_dir": str(checkpoint_dir)}
    if not meta_file.is_file():
        # Also accept standard HF trainer_state.json
        hf_state = checkpoint_dir / "trainer_state.json"
        if hf_state.is_file():
            data = json.loads(hf_state.read_text(encoding="utf-8"))
            return {"valid": True, "format": "hf_trainer_state", "step": data.get("global_step", 0), "checkpoint_dir": str(checkpoint_dir)}
        return {"valid": False, "reason": "metadata_missing", "checkpoint_dir": str(checkpoint_dir)}

    data = json.loads(meta_file.read_text(encoding="utf-8"))
    if "step" not in data or "stage" not in data:
        return {"valid": False, "reason": "corrupt_metadata", "checkpoint_dir": str(checkpoint_dir)}
    return {"valid": True, "format": "umkm_meta", "metadata": data, "checkpoint_dir": str(checkpoint_dir)}


def find_latest_checkpoint(checkpoint_root: Path) -> Path | None:
    """Locate the highest-step valid checkpoint directory under checkpoint_root."""
    if not checkpoint_root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in checkpoint_root.iterdir():
        if not child.is_dir():
            continue
        check = verify_checkpoint_integrity(child)
        if not check.get("valid"):
            continue
        step = int(check.get("metadata", {}).get("step", check.get("step", 0)))
        candidates.append((step, child))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]
