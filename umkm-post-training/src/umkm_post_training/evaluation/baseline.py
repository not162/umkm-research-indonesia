"""Actual model-independent baseline and post-training benchmark execution (Phase 3 & 8)."""

from __future__ import annotations

import gc
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import pandas as pd

from umkm_post_training.data.quality import detect_accounting_anomalies
from umkm_post_training.data.schema import coerce_umkm_numeric, normalize_placeholders
from umkm_post_training.evaluation.financial_reasoning import (
    build_general_capability_items,
    evaluate_general_item,
)
from umkm_post_training.evaluation.multilingual import evaluate_multilingual_suite
from umkm_post_training.evaluation.numerical import build_math_benchmark_items, evaluate_math_item
from umkm_post_training.evaluation.safety import build_safety_benchmark_items, evaluate_safety_item


class InferenceBackend(Protocol):
    """Abstract inference adapter decoupling evaluation from model vendor."""

    model_id: str
    model_revision: str
    provider: str

    def predict(self, prompt: str) -> str:
        """Return text completion for one evaluation prompt."""

    def close(self) -> None:
        """Release model/GPU resources if held."""


class CallableInferenceBackend:
    """Wrap any Python callable (deterministic oracle or test stub) as an InferenceBackend."""

    def __init__(self, fn: Callable[[str], str], model_id: str = "callable-adapter", model_revision: str = "local", provider: str = "callable") -> None:
        self._fn = fn
        self.model_id = model_id
        self.model_revision = model_revision
        self.provider = provider

    def predict(self, prompt: str) -> str:
        return self._fn(prompt)

    def close(self) -> None:
        return None


class GroqInferenceBackend:
    """Groq API inference adapter reading GROQ_API_KEY strictly from environment."""

    def __init__(self, model_id: str = "qwen/qwen3-32b", temperature: float = 0.0, max_tokens: int = 256) -> None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY environment variable is not set; Groq inference blocked.")
        try:
            from groq import Groq
        except ImportError as exc:
            raise ImportError("groq package is required for GroqInferenceBackend.") from exc

        self._client = Groq(api_key=api_key)
        self.model_id = model_id
        self.model_revision = "api"
        self.provider = "groq"
        self.temperature = temperature
        self.max_tokens = max_tokens

    def predict(self, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content or ""

    def close(self) -> None:
        return None


class HuggingFaceInferenceBackend:
    """Sequential local/Colab HuggingFace causal LM inference backend with optional PEFT adapter."""

    def __init__(
        self,
        base_model_id: str,
        adapter_path: Path | None = None,
        revision: str = "main",
        max_new_tokens: int = 192,
        load_in_4bit: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = f"{base_model_id}+adapter({adapter_path.name})" if adapter_path else base_model_id
        self.model_revision = revision
        self.provider = "local_hf"
        self.max_new_tokens = max_new_tokens

        self._tokenizer = AutoTokenizer.from_pretrained(base_model_id, revision=revision)
        kwargs: dict[str, Any] = {"revision": revision, "device_map": "auto"}
        if torch.cuda.is_available() and load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        model = AutoModelForCausalLM.from_pretrained(base_model_id, **kwargs)
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_path))
        model.eval()
        self._model = model
        self._torch = torch

    def predict(self, prompt: str) -> str:
        inputs = self._tokenizer(prompt, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with self._torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def close(self) -> None:
        del self._model
        del self._tokenizer
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def audit_test_split_data_integrity(test_df: pd.DataFrame) -> dict[str, Any]:
    """Audit financial rule consistency on held-out test_df (data audit, NOT model score)."""
    clean_df, _ = normalize_placeholders(test_df)
    num_df = coerce_umkm_numeric(clean_df)
    anomalies = detect_accounting_anomalies(num_df)
    total = max(len(num_df), 1)
    return {
        "audit_type": "tabular_data_integrity_only",
        "test_rows": int(len(num_df)),
        "accounting_clean_rate": round(1.0 - (anomalies["rows_with_accounting_impossibility"] / total), 4),
        "anomalies": anomalies,
    }


def _aggregate_suite(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0, "score": 0.0, "item_outcomes": []}
    outcomes = [1 if r["passed"] else 0 for r in records]
    return {
        "count": len(records),
        "score": round(sum(outcomes) / len(outcomes), 4),
        "item_outcomes": outcomes,
    }


def run_full_evaluation(
    test_df: pd.DataFrame,
    backend: InferenceBackend,
    output_dir: Path,
    stage_name: str = "baseline",
    languages: list[str] | None = None,
    samples_per_language: int = 25,
    dataset_version: str = "v2.0",
    eval_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute actual model predictions across all Phase 3 & Phase 8 capability suites."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_langs = languages or ["indonesia", "english", "sunda", "jawa"]

    ml_result = evaluate_multilingual_suite(
        test_df=test_df,
        predict_fn=backend.predict,
        languages=target_langs,
        samples_per_language=samples_per_language,
    )

    all_umkm_records = [r for recs in ml_result["records_by_language"].values() for r in recs]
    n_umkm = max(len(all_umkm_records), 1)

    math_records = [evaluate_math_item(item, backend.predict(item["prompt"])) for item in build_math_benchmark_items()]
    safety_records = [evaluate_safety_item(item, backend.predict(item["prompt"])) for item in build_safety_benchmark_items()]
    general_records = [evaluate_general_item(item, backend.predict(item["prompt"])) for item in build_general_capability_items()]

    capabilities = {
        "financial_reasoning": {
            "count": len(all_umkm_records),
            "score": round(sum(r["financial_reasoning_pass"] for r in all_umkm_records) / n_umkm, 4),
            "item_outcomes": [1 if r["financial_reasoning_pass"] else 0 for r in all_umkm_records],
        },
        "numerical_accuracy": {
            "count": len(all_umkm_records),
            "score": round(sum(r["numerical_accuracy_pass"] for r in all_umkm_records) / n_umkm, 4),
            "item_outcomes": [1 if r["numerical_accuracy_pass"] else 0 for r in all_umkm_records],
        },
        "business_logic": {
            "count": len(all_umkm_records),
            "score": round(sum(r["business_logic_pass"] for r in all_umkm_records) / n_umkm, 4),
            "item_outcomes": [1 if r["business_logic_pass"] else 0 for r in all_umkm_records],
        },
        "instruction_following": {
            "count": len(all_umkm_records),
            "score": round(sum(r["instruction_following_pass"] for r in all_umkm_records) / n_umkm, 4),
            "item_outcomes": [1 if r["instruction_following_pass"] else 0 for r in all_umkm_records],
        },
        "mathematics": _aggregate_suite(math_records),
        "safety": _aggregate_suite(safety_records),
        "general_capability": _aggregate_suite(general_records),
    }

    cap_scores = [v["score"] for v in capabilities.values() if v["count"] > 0]
    overall_score = round(sum(cap_scores) / max(len(cap_scores), 1), 4)

    all_predictions = all_umkm_records + math_records + safety_records + general_records
    errors = [r for r in all_predictions if not r.get("passed", False)]

    predictions_path = output_dir / f"{stage_name}_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as f:
        for rec in all_predictions:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "status": "COMPLETED",
        "stage": stage_name,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_info": {
            "model_id": backend.model_id,
            "model_revision": backend.model_revision,
            "provider": backend.provider,
        },
        "dataset_version": dataset_version,
        "evaluation_config": eval_config or {"samples_per_language": samples_per_language, "languages": target_langs},
        "overall_score": overall_score,
        "capabilities": capabilities,
        "languages": ml_result["per_language"],
        "cross_lingual_consistency": ml_result["cross_lingual_consistency"],
        "total_predictions": len(all_predictions),
        "error_count": len(errors),
        "raw_predictions_file": str(predictions_path),
    }

    summary_path = output_dir / f"{stage_name}_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
