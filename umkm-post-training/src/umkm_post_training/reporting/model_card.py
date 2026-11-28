"""Truthful Model Card generator grounded exclusively in verified config & eval outputs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from umkm_post_training.config.validator import PostTrainingConfig


def _load_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def generate_model_card(
    post_config: PostTrainingConfig,
    output_path: Path,
    baseline_metrics_path: Path | None = None,
    post_metrics_path: Path | None = None,
    regression_report_path: Path | None = None,
    training_summary_path: Path | None = None,
) -> Path:
    """Render Model Card markdown without fabricating scores for unexecuted stages."""
    baseline = _load_optional_json(baseline_metrics_path)
    post_eval = _load_optional_json(post_metrics_path)
    regression = _load_optional_json(regression_report_path)
    training = _load_optional_json(training_summary_path)

    m = post_config.model
    t = post_config.training
    q = post_config.quantization
    lora = post_config.lora

    train_status = training.get("status", "NOT RUN") if training else "NOT RUN"
    base_status = baseline.get("status", "NOT RUN") if baseline else "NOT RUN"
    post_status = post_eval.get("status", "NOT RUN") if post_eval else "NOT RUN"
    reg_status = regression.get("acceptance_decision", "NOT RUN") if regression else "NOT RUN"

    lines = [
        "# Model Card: UMKM Post-Training & Alignment Predictor (v2.0)",
        "",
        f"- **Generated At (UTC)**: {datetime.now(timezone.utc).isoformat()}",
        f"- **Base Model**: `{m.base_model_id}` (`revision={m.model_revision}`)",
        f"- **Tokenizer**: `{m.tokenizer_id}`",
        f"- **Training Backend**: `{m.training_backend}` | **Inference Provider**: `{m.inference_provider}`",
        "- **Target Execution Hardware**: Google Colab NVIDIA T4 (16 GB nominal VRAM)",
        "- **Languages**: Indonesian (`id`), English (`en`), Sundanese (`su`), Javanese (`jv`)",
        "- **License**: Apache-2.0",
        "",
        "## Training & Quantization Configuration (Initial Experimental Defaults)",
        f"- **Method**: `{t.method}` (`load_in_4bit={q.load_in_4bit}`, `quant_type={q.bnb_4bit_quant_type}`, `double_quant={q.bnb_4bit_use_double_quant}`, `compute_dtype={q.bnb_4bit_compute_dtype}`)",
        f"- **LoRA**: `r={lora.r}`, `lora_alpha={lora.lora_alpha}`, `lora_dropout={lora.lora_dropout}`",
        f"- **Batching**: `per_device_train_batch_size={t.per_device_train_batch_size}`, `gradient_accumulation_steps={t.gradient_accumulation_steps}`, `max_seq_length={t.max_seq_length}`, `gradient_checkpointing={t.gradient_checkpointing}`",
        f"- **Optimizer / Seed**: `{t.optim}`, `lr={t.learning_rate}`, `seed={post_config.reproducibility.seed}`",
        "",
        "## Execution & Evaluation Status",
        f"- **GPU Training Status**: `{train_status}`",
        f"- **Baseline Evaluation Status**: `{base_status}`",
        f"- **Post-Trained Evaluation Status**: `{post_status}`",
        f"- **Anti-Regression Gate**: `{reg_status}`",
        "",
    ]

    if baseline and baseline.get("status") == "COMPLETED":
        lines.append("## Baseline Evaluation Scores (Observed)")
        lines.append("| Capability | Score | Samples |")
        lines.append("| :--- | :--- | :--- |")
        for cap, vals in baseline.get("capabilities", {}).items():
            lines.append(f"| {cap} | {vals['score']:.4f} | {vals['count']} |")
        lines.append("")
    else:
        lines.append("## Baseline Evaluation Scores")
        lines.append("- `NOT RUN` (awaiting real model inference on Colab T4 or authorized API).")
        lines.append("")

    if regression:
        lines.append("## Base vs Post-Trained Regression Comparison (Observed)")
        lines.append("| Metric | Base | Post-Trained | Abs Diff | Status |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for cap, comp in regression.get("capability_comparisons", {}).items():
            lines.append(
                f"| {cap} | {comp['baseline_score']:.4f} | {comp['post_trained_score']:.4f} | "
                f"{comp['absolute_diff']:+.4f} | {comp['status']} |"
            )
        lines.append("")

    lines.extend([
        "## Intended Use & Limitations",
        "- Intended for Indonesian MSME (UMKM) financial reasoning, profit-margin arithmetic, and accounting anomaly flagging.",
        "- Out-of-scope: fully automated loan underwriting without human audit.",
        "- Regional language outputs (Sundanese/Javanese) require native human validation before claiming production fluency.",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
