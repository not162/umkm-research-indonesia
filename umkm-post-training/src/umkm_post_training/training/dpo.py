"""T4-aware Direct Preference Optimization (DPO) trainer wrapper via HuggingFace TRL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from umkm_post_training.config.validator import HardwareConfig, PostTrainingConfig
from umkm_post_training.training.checkpoint import save_checkpoint_metadata
from umkm_post_training.training.hardware import run_hardware_preflight
from umkm_post_training.training.model_loader import load_qlora_base_model, unload_model_resources
from umkm_post_training.training.qlora import build_lora_config_dict, to_peft_lora_config
from umkm_post_training.training.recovery import recommend_oom_recovery


def load_dpo_jsonl(path: Path) -> list[dict[str, str]]:
    """Load validated prompt/chosen/rejected records for DPO."""
    if not path.is_file():
        raise FileNotFoundError(f"DPO dataset file missing: {path}")
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            records.append(
                {
                    "prompt": item["prompt"],
                    "chosen": item["chosen"],
                    "rejected": item["rejected"],
                }
            )
    if not records:
        raise ValueError(f"DPO dataset at {path} is empty.")
    return records


def run_dpo_training(
    dpo_path: Path,
    post_config: PostTrainingConfig,
    hw_config: HardwareConfig,
    output_dir: Path,
    checkpoint_dir: Path,
    cache_dir: Path | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Execute memory-efficient PEFT DPO alignment on Colab T4 (ref_model=None shares frozen base)."""
    preflight = run_hardware_preflight(post_config, hw_config, require_cuda=True)
    if preflight.status != "PASSED":
        return {"status": "BLOCKED", "stage": "dpo", "preflight": preflight.to_dict()}

    records = load_dpo_jsonl(dpo_path)
    if smoke_test:
        records = records[: min(6, len(records))]

    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    dataset = Dataset.from_list(records)
    model, tokenizer = load_qlora_base_model(post_config, hw_config, cache_dir=cache_dir)
    lora_cfg = to_peft_lora_config(build_lora_config_dict(post_config))

    d = post_config.dpo
    t = post_config.training
    use_fp16 = preflight.recommended_compute_dtype == "float16"
    dpo_args = DPOConfig(
        output_dir=str(checkpoint_dir),
        beta=d.beta,
        max_prompt_length=d.max_prompt_length,
        max_length=d.max_length,
        per_device_train_batch_size=d.per_device_train_batch_size,
        gradient_accumulation_steps=d.gradient_accumulation_steps,
        learning_rate=t.learning_rate * 0.25,
        num_train_epochs=1 if smoke_test else d.num_train_epochs,
        max_steps=2 if smoke_test else -1,
        optim=t.optim,
        fp16=use_fp16,
        bf16=not use_fp16,
        gradient_checkpointing=t.gradient_checkpointing,
        logging_steps=1 if smoke_test else t.logging_steps,
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        seed=post_config.reproducibility.seed,
        report_to="none",
    )

    try:
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=dataset,
            peft_config=lora_cfg,
            args=dpo_args,
        )
        train_result = trainer.train()
        adapter_out = output_dir / ("dpo_smoke_adapter" if smoke_test else "dpo_adapter")
        adapter_out.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(adapter_out))
        tokenizer.save_pretrained(str(adapter_out))

        metrics = dict(train_result.metrics)
        save_checkpoint_metadata(
            checkpoint_dir=adapter_out,
            step=int(train_result.global_step),
            epoch=float(metrics.get("epoch", 0.0)),
            metrics=metrics,
            config_snapshot=post_config.model_dump(),
            stage="dpo_smoke" if smoke_test else "dpo",
        )
        return {
            "status": "PASSED",
            "stage": "dpo_smoke" if smoke_test else "dpo",
            "adapter_path": str(adapter_out),
            "pair_count": len(dataset),
            "metrics": metrics,
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return {
                "status": "FAILED_OOM",
                "error": str(exc),
                "recovery": recommend_oom_recovery(post_config, hw_config, preflight.probe.vram_total_gb),
            }
        raise
    finally:
        unload_model_resources(model, tokenizer)
