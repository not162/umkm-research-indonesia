"""T4-aware Supervised Fine-Tuning (SFT) execution wrapper via HuggingFace TRL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from umkm_post_training.config.validator import HardwareConfig, PostTrainingConfig
from umkm_post_training.training.checkpoint import save_checkpoint_metadata
from umkm_post_training.training.hardware import run_hardware_preflight
from umkm_post_training.training.model_loader import load_qlora_base_model, unload_model_resources
from umkm_post_training.training.qlora import build_lora_config_dict, to_peft_lora_config
from umkm_post_training.training.recovery import prepare_resume_checkpoint, recommend_oom_recovery


def format_sft_prompt(record: dict[str, Any]) -> str:
    """Render an instruction/input/output SFT sample into deterministic training text."""
    instruction = record["instruction"].strip()
    user_input = record.get("input", "").strip()
    output = record["output"].strip()
    if user_input:
        return f"### Instruction:\n{instruction}\n\n### Input:\n{user_input}\n\n### Response:\n{output}"
    return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"


def load_sft_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    """Load and validate one or more multilingual SFT JSONL files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"SFT dataset file missing: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    if not rows:
        raise ValueError("Loaded SFT dataset is empty.")
    return rows


def run_sft_training(
    sft_paths: list[Path],
    post_config: PostTrainingConfig,
    hw_config: HardwareConfig,
    output_dir: Path,
    checkpoint_dir: Path,
    cache_dir: Path | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Execute QLoRA SFT training on Colab T4 after strict hardware preflight."""
    preflight = run_hardware_preflight(post_config, hw_config, require_cuda=True)
    if preflight.status != "PASSED":
        return {"status": "BLOCKED", "stage": "sft", "preflight": preflight.to_dict()}

    records = load_sft_jsonl(sft_paths)
    texts = [{"text": format_sft_prompt(r)} for r in records]
    if smoke_test:
        texts = texts[: min(8, len(texts))]

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    dataset = Dataset.from_list(texts)
    resume_info = prepare_resume_checkpoint(checkpoint_dir)
    model, tokenizer = load_qlora_base_model(post_config, hw_config, cache_dir=cache_dir)
    lora_cfg = to_peft_lora_config(build_lora_config_dict(post_config))

    t = post_config.training
    use_fp16 = preflight.recommended_compute_dtype == "float16"
    sft_args = SFTConfig(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=t.per_device_train_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        num_train_epochs=1 if smoke_test else t.num_train_epochs,
        max_steps=2 if smoke_test else -1,
        warmup_ratio=t.warmup_ratio,
        lr_scheduler_type=t.lr_scheduler_type,
        weight_decay=t.weight_decay,
        optim=t.optim,
        fp16=use_fp16,
        bf16=not use_fp16,
        gradient_checkpointing=t.gradient_checkpointing,
        max_length=t.max_seq_length,
        dataset_text_field="text",
        logging_steps=1 if smoke_test else t.logging_steps,
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        seed=post_config.reproducibility.seed,
        report_to="none",
    )

    try:
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            peft_config=lora_cfg,
            args=sft_args,
        )
        train_result = trainer.train(resume_from_checkpoint=resume_info["checkpoint_path"] if resume_info["resumable"] else None)
        adapter_out = output_dir / ("sft_smoke_adapter" if smoke_test else "sft_adapter")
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
            stage="sft_smoke" if smoke_test else "sft",
        )
        return {
            "status": "PASSED",
            "stage": "sft_smoke" if smoke_test else "sft",
            "adapter_path": str(adapter_out),
            "sample_count": len(dataset),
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
