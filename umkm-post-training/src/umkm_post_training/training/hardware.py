"""CUDA/T4 hardware detection, VRAM/RAM checks, and preflight gating (Phase 7 Sprint 7.5)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

import psutil

from umkm_post_training.config.validator import HardwareConfig, PostTrainingConfig


@dataclass(frozen=True)
class HardwareProbe:
    cuda_available: bool
    gpu_name: str
    is_t4: bool
    vram_total_gb: float
    cuda_capability_major: int
    cuda_capability_minor: int
    native_bf16_supported: bool
    system_ram_gb: float
    cpu_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreflightResult:
    status: str  # PASSED | BLOCKED
    reasons: list[str]
    warnings: list[str]
    estimated_vram_gb: float
    recommended_compute_dtype: str
    recommended_smaller_models: list[str]
    probe: HardwareProbe

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["probe"] = self.probe.to_dict()
        return payload


def probe_hardware() -> HardwareProbe:
    """Inspect local or Colab GPU, VRAM, SM capability, and system RAM."""
    mem_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    cpus = os.cpu_count() or 1
    cuda_available = False
    gpu_name = "CPU Only"
    vram_gb = 0.0
    sm_major, sm_minor = 0, 0

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(torch.cuda.get_device_name(0))
            vram_gb = round(props.total_memory / (1024**3), 2)
            sm_major = int(props.major)
            sm_minor = int(props.minor)
    except ImportError:
        pass

    return HardwareProbe(
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        is_t4=("t4" in gpu_name.lower()),
        vram_total_gb=vram_gb,
        cuda_capability_major=sm_major,
        cuda_capability_minor=sm_minor,
        native_bf16_supported=(cuda_available and sm_major >= 8),
        system_ram_gb=mem_gb,
        cpu_count=cpus,
    )


def estimate_model_params_billions(model_id: str, hw_config: HardwareConfig) -> float | None:
    """Resolve parameter count (in billions) from registry or model identifier pattern."""
    if model_id in hw_config.model_parameter_registry_billions:
        return float(hw_config.model_parameter_registry_billions[model_id])
    low = model_id.lower()
    for tag, size in (("0.5b", 0.5), ("1.5b", 1.5), ("3b", 3.0), ("7b", 7.0), ("8b", 8.0), ("14b", 14.0), ("27b", 27.0), ("32b", 32.0)):
        if tag in low:
            return size
    return None


def estimate_qlora_vram_gb(
    params_billions: float,
    max_seq_length: int,
    per_device_batch_size: int,
    lora_r: int,
    hw_config: HardwareConfig,
) -> float:
    """Conservative peak VRAM estimator for 4-bit NF4 QLoRA training on T4."""
    budget = hw_config.estimated_memory_budget
    base_4bit_gb = params_billions * budget.bytes_per_4bit_param_with_quant
    lora_and_opt_gb = max(0.3, params_billions * 0.12 * (lora_r / 8.0))
    activation_gb = 0.8 * per_device_batch_size * (max_seq_length / 512.0) * max(1.0, params_billions / 1.5)
    return round(base_4bit_gb + lora_and_opt_gb + activation_gb + budget.overhead_buffer_gb, 2)


def run_hardware_preflight(
    post_config: PostTrainingConfig,
    hw_config: HardwareConfig,
    probe: HardwareProbe | None = None,
    require_cuda: bool = True,
) -> PreflightResult:
    """Run strict T4 compatibility and VRAM preflight checks before loading any model."""
    hw = probe or probe_hardware()
    reasons: list[str] = []
    warnings: list[str] = []

    if require_cuda and not hw.cuda_available and not hw_config.policies.allow_cpu_qlora_training:
        reasons.append(
            f"CUDA GPU not available (detected '{hw.gpu_name}'). QLoRA training must execute on Colab T4, not local CPU."
        )

    if hw.system_ram_gb < hw_config.min_system_ram_gb:
        reasons.append(
            f"System RAM {hw.system_ram_gb:.2f} GB is below minimum {hw_config.min_system_ram_gb:.2f} GB."
        )

    sm_float = hw.cuda_capability_major + (hw.cuda_capability_minor / 10.0)
    recommended_dtype = post_config.quantization.bnb_4bit_compute_dtype
    if hw.cuda_available and hw_config.enforce_fp16_when_sm_below_bf16 and sm_float < hw_config.min_sm_for_native_bf16:
        if recommended_dtype == "bfloat16":
            warnings.append(
                f"GPU SM {sm_float:.1f} (< {hw_config.min_sm_for_native_bf16}) lacks native bf16; overriding compute dtype to float16."
            )
            recommended_dtype = "float16"

    params_b = estimate_model_params_billions(post_config.model.base_model_id, hw_config)
    if params_b is None:
        warnings.append(
            f"Unknown parameter count for '{post_config.model.base_model_id}'; assuming 1.5B for conservative estimate."
        )
        params_b = 1.5

    est_vram = estimate_qlora_vram_gb(
        params_billions=params_b,
        max_seq_length=post_config.training.max_seq_length,
        per_device_batch_size=post_config.training.per_device_train_batch_size,
        lora_r=post_config.lora.r,
        hw_config=hw_config,
    )

    if params_b > hw_config.max_4bit_params_billions_single_t4:
        reasons.append(
            f"Model '{post_config.model.base_model_id}' (~{params_b}B params) exceeds single-T4 4-bit safety limit "
            f"({hw_config.max_4bit_params_billions_single_t4}B). Will NOT silently downgrade."
        )

    if hw.cuda_available and est_vram > (hw.vram_total_gb * 0.92):
        reasons.append(
            f"Estimated peak VRAM ({est_vram:.2f} GB) exceeds 92% of detected VRAM ({hw.vram_total_gb:.2f} GB)."
        )

    smaller_candidates = [
        name
        for name, size in sorted(hw_config.model_parameter_registry_billions.items(), key=lambda x: x[1])
        if size <= hw_config.max_4bit_params_billions_single_t4
    ]

    status = "BLOCKED" if reasons else "PASSED"
    return PreflightResult(
        status=status,
        reasons=reasons,
        warnings=warnings,
        estimated_vram_gb=est_vram,
        recommended_compute_dtype=recommended_dtype,
        recommended_smaller_models=smaller_candidates,
        probe=hw,
    )
