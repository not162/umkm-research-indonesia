"""CLI Phase 3: Run baseline model benchmark (never simulated)."""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from umkm_post_training.config.loader import load_all_configs, resolve_paths, set_global_seed
from umkm_post_training.evaluation.baseline import (
    GroqInferenceBackend,
    HuggingFaceInferenceBackend,
    audit_test_split_data_integrity,
    run_full_evaluation,
)
from umkm_post_training.training.hardware import probe_hardware


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 3 baseline evaluation or report BLOCKED if no inference backend.")
    parser.add_argument("--provider", choices=["auto", "local_hf", "groq", "audit_only"], default="auto")
    parser.add_argument("--samples-per-lang", type=int, default=25)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)
    set_global_seed(configs.post_training.reproducibility.seed)

    test_split_path = paths.output_root / "datasets" / "test_split.jsonl"
    if not test_split_path.is_file():
        raise FileNotFoundError(f"Isolated test split missing at {test_split_path}. Run validate_data.py first.")
    test_df = pd.read_json(test_split_path, lines=True, dtype=str)

    baseline_dir = paths.output_root / "benchmarks" / "baseline"
    integrity = audit_test_split_data_integrity(test_df)
    (baseline_dir / "data_integrity_audit.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")

    if args.provider == "audit_only":
        print("[PHASE 3] Test split data integrity audit saved (model inference NOT RUN).")
        return 0

    backend = None
    probe = probe_hardware()
    provider = args.provider
    if provider == "auto":
        provider = "local_hf" if probe.cuda_available else "groq"

    try:
        if provider == "local_hf":
            if not probe.cuda_available:
                raise RuntimeError("No CUDA GPU detected locally for HuggingFace baseline inference.")
            backend = HuggingFaceInferenceBackend(
                base_model_id=configs.post_training.model.base_model_id,
                revision=configs.post_training.model.model_revision,
            )
        elif provider == "groq":
            model_id = configs.post_training.model.optional_api_model_id or "qwen/qwen3-32b"
            backend = GroqInferenceBackend(model_id=model_id)
    except Exception as exc:
        blocked = {
            "status": "BLOCKED",
            "reason": str(exc),
            "note": "Model inference was NOT simulated. Run on Colab T4 or supply GROQ_API_KEY.",
        }
        (baseline_dir / "baseline_status.json").write_text(json.dumps(blocked, indent=2), encoding="utf-8")
        print(f"[PHASE 3] BLOCKED: {exc}")
        return 0

    try:
        report = run_full_evaluation(
            test_df=test_df,
            backend=backend,
            output_dir=baseline_dir,
            stage_name="baseline",
            languages=configs.benchmark.languages,
            samples_per_language=args.samples_per_lang,
            dataset_version="v2.0-test-split",
        )
        print(f"[PHASE 3] Baseline COMPLETED | overall_score={report['overall_score']}")
    finally:
        if backend is not None:
            backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
