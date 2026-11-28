"""NVIDIA T4 hardware detection, QLoRA configuration, training orchestration, checkpoints, and OOM recovery."""

from umkm_post_training.training.checkpoint import (
    find_latest_checkpoint,
    save_checkpoint_metadata,
    verify_checkpoint_integrity,
)
from umkm_post_training.training.dpo import load_dpo_jsonl, run_dpo_training
from umkm_post_training.training.hardware import (
    HardwareProbe,
    PreflightResult,
    estimate_qlora_vram_gb,
    probe_hardware,
    run_hardware_preflight,
)
from umkm_post_training.training.model_loader import (
    ModelAdapterSpec,
    check_tokenizer_compatibility,
    load_qlora_base_model,
    resolve_model_adapter_spec,
    unload_model_resources,
)
from umkm_post_training.training.qlora import (
    build_bnb_config_dict,
    build_lora_config_dict,
    to_hf_bnb_config,
    to_peft_lora_config,
    validate_qlora_settings,
)
from umkm_post_training.training.recovery import (
    prepare_resume_checkpoint,
    recommend_oom_recovery,
)
from umkm_post_training.training.sft import format_sft_prompt, load_sft_jsonl, run_sft_training

__all__ = [
    "HardwareProbe",
    "ModelAdapterSpec",
    "PreflightResult",
    "build_bnb_config_dict",
    "build_lora_config_dict",
    "check_tokenizer_compatibility",
    "estimate_qlora_vram_gb",
    "find_latest_checkpoint",
    "format_sft_prompt",
    "load_dpo_jsonl",
    "load_qlora_base_model",
    "load_sft_jsonl",
    "prepare_resume_checkpoint",
    "probe_hardware",
    "recommend_oom_recovery",
    "resolve_model_adapter_spec",
    "run_dpo_training",
    "run_hardware_preflight",
    "run_sft_training",
    "save_checkpoint_metadata",
    "to_hf_bnb_config",
    "to_peft_lora_config",
    "unload_model_resources",
    "validate_qlora_settings",
    "verify_checkpoint_integrity",
]
