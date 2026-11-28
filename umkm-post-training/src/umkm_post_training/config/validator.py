"""Pydantic validation schemas for centralized configs and canonical TOC."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ProjectMetadata(BaseModel):
    project_name: str
    version: str
    status: str
    notes: str = ""


class ModelAdapterConfig(BaseModel):
    base_model_id: str = Field(min_length=1)
    tokenizer_id: str = Field(min_length=1)
    model_revision: str = "main"
    trust_remote_code: bool = False
    training_backend: Literal["trl", "unsloth", "hf_trainer"] = "trl"
    inference_provider: Literal["local_hf", "groq", "callable"] = "local_hf"
    optional_api_provider: str | None = None
    optional_api_model_id: str | None = None


class ReproducibilityConfig(BaseModel):
    seed: int = 42
    deterministic_cudnn: bool = True


class TrainingHyperparams(BaseModel):
    method: Literal["qlora", "lora"] = "qlora"
    per_device_train_batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(ge=1)
    gradient_checkpointing: bool = True
    max_seq_length: int = Field(ge=64, le=8192)
    learning_rate: float = Field(gt=0.0, lt=1.0)
    num_train_epochs: int = Field(ge=1)
    warmup_ratio: float = Field(ge=0.0, le=0.5)
    lr_scheduler_type: str = "cosine"
    weight_decay: float = Field(ge=0.0, le=1.0)
    optim: str = "paged_adamw_8bit"
    logging_steps: int = Field(ge=1, default=10)
    save_steps: int = Field(ge=1, default=50)
    save_total_limit: int = Field(ge=1, default=2)


class DPOHyperparams(BaseModel):
    beta: float = Field(gt=0.0, le=2.0)
    max_prompt_length: int = Field(ge=32)
    max_length: int = Field(ge=64)
    per_device_train_batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(ge=1)
    num_train_epochs: int = Field(ge=1)

    @model_validator(mode="after")
    def _prompt_fits_length(self) -> "DPOHyperparams":
        if self.max_prompt_length >= self.max_length:
            raise ValueError("dpo.max_prompt_length must be strictly smaller than dpo.max_length")
        return self


class LoraSettings(BaseModel):
    r: int = Field(ge=1, le=256)
    lora_alpha: int = Field(ge=1)
    lora_dropout: float = Field(ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = Field(min_length=1)


class QuantizationSettings(BaseModel):
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: Literal["float16", "bfloat16", "float32"] = "float16"


class PostTrainingConfig(BaseModel):
    metadata: ProjectMetadata
    model: ModelAdapterConfig
    reproducibility: ReproducibilityConfig
    training: TrainingHyperparams
    dpo: DPOHyperparams
    lora: LoraSettings
    quantization: QuantizationSettings


class HardwareMemoryBudget(BaseModel):
    max_seq_length_safe_default: int = Field(ge=64)
    max_seq_length_fallback: int = Field(ge=64)
    overhead_buffer_gb: float = Field(gt=0.0)
    bytes_per_4bit_param_with_quant: float = Field(gt=0.1)


class HardwarePolicies(BaseModel):
    allow_silent_model_downgrade: bool = False
    allow_silent_full_finetuning_fallback: bool = False
    allow_cpu_qlora_training: bool = False


class HardwareConfig(BaseModel):
    target_environment: str
    nominal_vram_gb: float = Field(gt=0.0)
    min_usable_vram_gb: float = Field(gt=0.0)
    min_system_ram_gb: float = Field(gt=0.0)
    t4_compute_capability: float = 7.5
    min_sm_for_native_bf16: float = 8.0
    enforce_fp16_when_sm_below_bf16: bool = True
    max_4bit_params_billions_single_t4: float = Field(gt=0.0)
    estimated_memory_budget: HardwareMemoryBudget
    model_parameter_registry_billions: dict[str, float]
    policies: HardwarePolicies


class RegressionThresholds(BaseModel):
    max_overall_degradation: float = Field(ge=0.0, le=0.5)
    max_capability_degradation: float = Field(ge=0.0, le=0.5)
    max_language_degradation: float = Field(ge=0.0, le=0.5)
    max_safety_degradation: float = Field(ge=0.0, le=0.1)
    max_math_degradation: float = Field(ge=0.0, le=0.5)
    max_general_degradation: float = Field(ge=0.0, le=0.5)
    confidence_level: float = Field(gt=0.5, lt=1.0)
    bootstrap_iterations: int = Field(ge=50)


class EvaluationSettings(BaseModel):
    default_sample_limit: int = Field(ge=1)
    numeric_tolerance_ratio: float = Field(ge=0.0, le=0.5)
    require_isolated_test_split: bool = True


class BenchmarkConfig(BaseModel):
    version: str
    strict_no_simulation: bool = True
    capabilities: list[str] = Field(min_length=1)
    languages: list[str] = Field(min_length=1)
    regression_thresholds: RegressionThresholds
    evaluation: EvaluationSettings


class LanguageSpec(BaseModel):
    code: str
    subdir: str
    instruction: str
    status_success: str
    status_needs_improvement: str
    status_anomaly: str
    human_validation_required: bool = True


class LanguageConfig(BaseModel):
    version: str
    supported_languages: list[str]
    provenance_labels: list[str]
    languages: dict[str, LanguageSpec]

    @model_validator(mode="after")
    def _all_supported_present(self) -> "LanguageConfig":
        missing = [lang for lang in self.supported_languages if lang not in self.languages]
        if missing:
            raise ValueError(f"Missing language definitions for: {missing}")
        return self


class ConfigBundle(BaseModel):
    post_training: PostTrainingConfig
    hardware: HardwareConfig
    benchmark: BenchmarkConfig
    language: LanguageConfig


def validate_canonical_toc(phases: list[dict[str, object]]) -> list[int]:
    """Verify exactly 10 canonical phases (0..9) exist without duplicates."""
    numbers = [int(item["phase"]) for item in phases]
    expected = list(range(10))
    if numbers != expected:
        raise ValueError(f"Canonical TOC must contain exactly phases {expected}, got {numbers}")
    return numbers


def validate_config_bundle(
    post_training: PostTrainingConfig,
    hardware: HardwareConfig,
    benchmark: BenchmarkConfig,
    language: LanguageConfig,
) -> ConfigBundle:
    """Cross-validate all loaded configs together."""
    missing_langs = set(benchmark.languages) - set(language.supported_languages)
    if missing_langs:
        raise ValueError(f"Benchmark languages missing from language_config: {sorted(missing_langs)}")
    if not benchmark.strict_no_simulation:
        raise ValueError("strict_no_simulation must remain True for scientific integrity")
    return ConfigBundle(
        post_training=post_training,
        hardware=hardware,
        benchmark=benchmark,
        language=language,
    )
