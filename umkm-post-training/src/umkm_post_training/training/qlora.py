"""QLoRA and BitsAndBytes 4-bit NF4 configuration builders and compatibility checks."""

from __future__ import annotations

from typing import Any

from umkm_post_training.config.validator import HardwareConfig, PostTrainingConfig
from umkm_post_training.training.hardware import HardwareProbe, run_hardware_preflight


def build_bnb_config_dict(
    post_config: PostTrainingConfig,
    compute_dtype_override: str | None = None,
) -> dict[str, Any]:
    """Build serializable 4-bit NF4 quantization configuration dictionary."""
    q = post_config.quantization
    return {
        "load_in_4bit": bool(q.load_in_4bit),
        "bnb_4bit_quant_type": q.bnb_4bit_quant_type,
        "bnb_4bit_use_double_quant": bool(q.bnb_4bit_use_double_quant),
        "bnb_4bit_compute_dtype": compute_dtype_override or q.bnb_4bit_compute_dtype,
    }


def build_lora_config_dict(post_config: PostTrainingConfig) -> dict[str, Any]:
    """Build serializable LoRA adapter configuration dictionary."""
    lora = post_config.lora
    return {
        "r": int(lora.r),
        "lora_alpha": int(lora.lora_alpha),
        "lora_dropout": float(lora.lora_dropout),
        "bias": lora.bias,
        "task_type": lora.task_type,
        "target_modules": list(lora.target_modules),
    }


def validate_qlora_settings(
    post_config: PostTrainingConfig,
    hw_config: HardwareConfig,
    probe: HardwareProbe | None = None,
    require_cuda: bool = False,
) -> dict[str, Any]:
    """Validate QLoRA settings and return compatibility summary without loading weights."""
    preflight = run_hardware_preflight(post_config, hw_config, probe=probe, require_cuda=require_cuda)
    issues: list[str] = list(preflight.reasons)

    if not post_config.quantization.load_in_4bit and not hw_config.policies.allow_silent_full_finetuning_fallback:
        issues.append("4-bit quantization is required on T4; full-precision fine-tuning fallback is disallowed.")
    if post_config.quantization.bnb_4bit_quant_type != "nf4":
        issues.append("bnb_4bit_quant_type should be 'nf4' for memory-optimal QLoRA.")

    return {
        "status": "BLOCKED" if issues else "READY",
        "issues": issues,
        "warnings": preflight.warnings,
        "bnb_config": build_bnb_config_dict(post_config, compute_dtype_override=preflight.recommended_compute_dtype),
        "lora_config": build_lora_config_dict(post_config),
        "estimated_vram_gb": preflight.estimated_vram_gb,
    }


def to_hf_bnb_config(bnb_dict: dict[str, Any]) -> Any:
    """Instantiate transformers.BitsAndBytesConfig from validated dict."""
    import torch
    from transformers import BitsAndBytesConfig

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return BitsAndBytesConfig(
        load_in_4bit=bnb_dict["load_in_4bit"],
        bnb_4bit_quant_type=bnb_dict["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bnb_dict["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=dtype_map[bnb_dict["bnb_4bit_compute_dtype"]],
    )


def to_peft_lora_config(lora_dict: dict[str, Any]) -> Any:
    """Instantiate peft.LoraConfig from validated dict."""
    from peft import LoraConfig

    return LoraConfig(**lora_dict)
