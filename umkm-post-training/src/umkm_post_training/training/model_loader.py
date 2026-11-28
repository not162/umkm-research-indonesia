"""Model-independent adapter resolution and sequential loading/unloading (Phase 7.1 & 7.3)."""

from __future__ import annotations

import gc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from umkm_post_training.config.validator import HardwareConfig, PostTrainingConfig
from umkm_post_training.training.hardware import HardwareProbe, run_hardware_preflight
from umkm_post_training.training.qlora import build_bnb_config_dict, to_hf_bnb_config


@dataclass(frozen=True)
class ModelAdapterSpec:
    base_model_id: str
    tokenizer_id: str
    model_revision: str
    trust_remote_code: bool
    training_backend: str
    inference_provider: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_model_adapter_spec(post_config: PostTrainingConfig) -> ModelAdapterSpec:
    """Decouple model, tokenizer, revision, training backend, and inference provider."""
    m = post_config.model
    return ModelAdapterSpec(
        base_model_id=m.base_model_id,
        tokenizer_id=m.tokenizer_id,
        model_revision=m.model_revision,
        trust_remote_code=m.trust_remote_code,
        training_backend=m.training_backend,
        inference_provider=m.inference_provider,
    )


def check_tokenizer_compatibility(
    tokenizer_id: str,
    model_revision: str = "main",
    trust_remote_code: bool = False,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Verify tokenizer loads cleanly and reports pad/eos token configuration."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            tokenizer_id,
            revision=model_revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        return {
            "status": "COMPATIBLE",
            "tokenizer_id": tokenizer_id,
            "vocab_size": len(tok),
            "eos_token": tok.eos_token,
            "pad_token": tok.pad_token,
            "has_chat_template": bool(getattr(tok, "chat_template", None)),
        }
    except Exception as exc:
        return {
            "status": "OFFLINE_UNAVAILABLE" if local_files_only else "ERROR",
            "tokenizer_id": tokenizer_id,
            "detail": str(exc),
        }


def load_qlora_base_model(
    post_config: PostTrainingConfig,
    hw_config: HardwareConfig,
    cache_dir: Path | None = None,
    probe: HardwareProbe | None = None,
) -> tuple[Any, Any]:
    """Load quantized base model and tokenizer ONLY after passing T4 preflight checks."""
    preflight = run_hardware_preflight(post_config, hw_config, probe=probe, require_cuda=True)
    if preflight.status != "PASSED":
        raise RuntimeError(f"Training preflight BLOCKED: {'; '.join(preflight.reasons)}")

    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = resolve_model_adapter_spec(post_config)
    bnb_dict = build_bnb_config_dict(post_config, compute_dtype_override=preflight.recommended_compute_dtype)
    bnb_cfg = to_hf_bnb_config(bnb_dict)

    tok = AutoTokenizer.from_pretrained(
        spec.tokenizer_id,
        revision=spec.model_revision,
        trust_remote_code=spec.trust_remote_code,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.float16 if bnb_dict["bnb_4bit_compute_dtype"] == "float16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        spec.base_model_id,
        revision=spec.model_revision,
        trust_remote_code=spec.trust_remote_code,
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
        device_map="auto",
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=post_config.training.gradient_checkpointing,
    )
    return model, tok


def unload_model_resources(model: Any = None, tokenizer: Any = None) -> None:
    """Explicitly release model/tokenizer and clear CUDA cache for sequential loading."""
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
