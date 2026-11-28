"""OOM protection advisor and checkpoint recovery utilities for Colab T4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from umkm_post_training.config.validator import HardwareConfig, PostTrainingConfig
from umkm_post_training.training.checkpoint import find_latest_checkpoint, verify_checkpoint_integrity


def recommend_oom_recovery(
    post_config: PostTrainingConfig,
    hw_config: HardwareConfig,
    available_vram_gb: float,
) -> dict[str, Any]:
    """Produce actionable OOM mitigation steps without silently changing model size."""
    suggestions: list[str] = []
    t = post_config.training
    if not t.gradient_checkpointing:
        suggestions.append("Enable training.gradient_checkpointing = true.")
    if t.per_device_train_batch_size > 1:
        suggestions.append(
            f"Reduce per_device_train_batch_size from {t.per_device_train_batch_size} to 1 and increase gradient_accumulation_steps."
        )
    if t.max_seq_length > hw_config.estimated_memory_budget.max_seq_length_fallback:
        suggestions.append(
            f"Reduce max_seq_length from {t.max_seq_length} to {hw_config.estimated_memory_budget.max_seq_length_fallback}."
        )
    if post_config.lora.r > 4:
        suggestions.append(f"Reduce lora.r from {post_config.lora.r} to 4 (lora_alpha=8).")
    suggestions.append("Execute sequential model loading/unloading and clear torch.cuda.empty_cache() before evaluation.")
    suggestions.append("If OOM persists on single T4, move training to A100/L4 or choose a smaller base_model_id explicitly.")

    return {
        "status": "OOM_RECOVERY_PLAN",
        "available_vram_gb": available_vram_gb,
        "current_model_id": post_config.model.base_model_id,
        "silent_model_change_allowed": False,
        "recommended_actions": suggestions,
    }


def prepare_resume_checkpoint(checkpoint_root: Path) -> dict[str, Any]:
    """Identify the latest intact checkpoint for safe Colab session resume."""
    latest = find_latest_checkpoint(checkpoint_root)
    if latest is None:
        return {"resumable": False, "checkpoint_path": None}
    integrity = verify_checkpoint_integrity(latest)
    return {
        "resumable": bool(integrity.get("valid", False)),
        "checkpoint_path": str(latest),
        "integrity": integrity,
    }
