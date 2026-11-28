"""Tests for T4 hardware preflight, QLoRA settings, OOM recovery, and checkpoint roundtrips."""

from __future__ import annotations

from pathlib import Path

from umkm_post_training.config.loader import load_all_configs, resolve_paths
from umkm_post_training.training.checkpoint import (
    find_latest_checkpoint,
    save_checkpoint_metadata,
    verify_checkpoint_integrity,
)
from umkm_post_training.training.hardware import HardwareProbe, probe_hardware, run_hardware_preflight
from umkm_post_training.training.qlora import validate_qlora_settings
from umkm_post_training.training.recovery import prepare_resume_checkpoint, recommend_oom_recovery


def test_local_hardware_probe_and_cpu_block() -> None:
    configs = load_all_configs(resolve_paths().config_dir)
    probe = probe_hardware()
    assert probe.system_ram_gb > 0
    if not probe.cuda_available:
        preflight = run_hardware_preflight(configs.post_training, configs.hardware, probe=probe, require_cuda=True)
        assert preflight.status == "BLOCKED"
        assert any("CUDA" in r for r in preflight.reasons)


def test_simulated_t4_passes_1_5b_and_blocks_27b_without_silent_downgrade() -> None:
    configs = load_all_configs(resolve_paths().config_dir)
    t4_probe = HardwareProbe(
        cuda_available=True,
        gpu_name="Tesla T4",
        is_t4=True,
        vram_total_gb=14.56,
        cuda_capability_major=7,
        cuda_capability_minor=5,
        native_bf16_supported=False,
        system_ram_gb=12.67,
        cpu_count=2,
    )

    ok = validate_qlora_settings(configs.post_training, configs.hardware, probe=t4_probe, require_cuda=True)
    assert ok["status"] == "READY"
    assert ok["bnb_config"]["bnb_4bit_compute_dtype"] == "float16"

    # Oversized 27B model MUST be BLOCKED rather than silently changed
    oversized_cfg = configs.post_training.model_copy(
        update={"model": configs.post_training.model.model_copy(update={"base_model_id": "Qwen/Qwen3.8-27B"})}
    )
    blocked = run_hardware_preflight(oversized_cfg, configs.hardware, probe=t4_probe, require_cuda=True)
    assert blocked.status == "BLOCKED"
    assert oversized_cfg.model.base_model_id == "Qwen/Qwen3.8-27B"
    assert "Qwen/Qwen2.5-1.5B-Instruct" in blocked.recommended_smaller_models


def test_checkpoint_save_reload_and_oom_recovery(tmp_path: Path) -> None:
    configs = load_all_configs(resolve_paths().config_dir)
    ckpt_1 = tmp_path / "checkpoints" / "checkpoint-10"
    ckpt_2 = tmp_path / "checkpoints" / "checkpoint-25"
    save_checkpoint_metadata(ckpt_1, step=10, epoch=0.2, metrics={"loss": 1.4}, config_snapshot={})
    save_checkpoint_metadata(ckpt_2, step=25, epoch=0.5, metrics={"loss": 1.1}, config_snapshot={})

    assert verify_checkpoint_integrity(ckpt_2)["valid"] is True
    latest = find_latest_checkpoint(tmp_path / "checkpoints")
    assert latest == ckpt_2

    resume = prepare_resume_checkpoint(tmp_path / "checkpoints")
    assert resume["resumable"] is True
    assert Path(resume["checkpoint_path"]) == ckpt_2

    oom_plan = recommend_oom_recovery(configs.post_training, configs.hardware, available_vram_gb=14.56)
    assert oom_plan["silent_model_change_allowed"] is False
    assert len(oom_plan["recommended_actions"]) >= 2
