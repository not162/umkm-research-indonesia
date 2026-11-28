"""Model-independent token length validation and truncation risk checks (Phase 4 Sprint 4.7)."""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


def load_tokenizer_or_fallback(
    tokenizer_id: str,
    model_revision: str = "main",
    trust_remote_code: bool = False,
    local_files_only: bool = True,
) -> tuple[Callable[[str], list[int]], str]:
    """Load an HF tokenizer when available locally, otherwise return a deterministic offline estimator."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            tokenizer_id,
            revision=model_revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        return (lambda text: tok.encode(text, add_special_tokens=True)), f"hf_tokenizer:{tokenizer_id}"
    except Exception as exc:
        logger.warning("HF tokenizer '%s' unavailable offline (%s); using heuristic token estimator.", tokenizer_id, exc)
        # Conservative BPE-like heuristic (~3.5 chars per token plus 4 special tokens)
        return (lambda text: list(range(max(1, (len(text) + 3) // 4 + 4)))), "offline_char_approx"


def audit_token_lengths(
    records: list[dict[str, Any]],
    encode_fn: Callable[[str], list[int]],
    max_seq_length: int = 512,
    measurement_mode: str = "unknown",
) -> dict[str, Any]:
    """Measure sequence length distribution and truncation risk against max_seq_length."""
    if not records:
        raise ValueError("Cannot audit token lengths on empty dataset.")

    lengths: list[int] = []
    for item in records:
        if "instruction" in item and "output" in item:
            text = f"{item['instruction']}\n{item.get('input', '')}\n{item['output']}"
        elif "prompt" in item and "chosen" in item:
            text = f"{item['prompt']}\n{item['chosen']}"
        else:
            text = str(item)
        lengths.append(len(encode_fn(text)))

    arr = np.asarray(lengths, dtype=float)
    exceeds = int(np.sum(arr > max_seq_length))
    return {
        "measurement_mode": measurement_mode,
        "sample_count": len(lengths),
        "max_seq_length_limit": max_seq_length,
        "mean_length": round(float(np.mean(arr)), 2),
        "median_length": round(float(np.median(arr)), 2),
        "std_dev": round(float(np.std(arr)), 2),
        "p95_length": round(float(np.percentile(arr, 95)), 2),
        "max_length": int(np.max(arr)),
        "exceeding_limit_count": exceeds,
        "truncation_rate": round(exceeds / len(lengths), 4),
    }
