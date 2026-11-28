"""CLI Phase 8: Post-trained evaluation and Base vs Post-Trained anti-regression comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from umkm_post_training.config.loader import load_all_configs, resolve_paths, set_global_seed
from umkm_post_training.evaluation.baseline import HuggingFaceInferenceBackend, run_full_evaluation
from umkm_post_training.evaluation.regression import compare_base_vs_post_trained
from umkm_post_training.training.hardware import probe_hardware


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 8 post-trained evaluation and regression analysis.")
    parser.add_argument("--adapter-path", type=str, default=None, help="Path to saved LoRA/QLoRA adapter directory.")
    parser.add_argument("--samples-per-lang", type=int, default=25)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)
    set_global_seed(configs.post_training.reproducibility.seed)

    base_metrics_path = paths.output_root / "benchmarks" / "baseline" / "baseline_metrics.json"
    post_dir = paths.output_root / "benchmarks" / "post_training"
    post_metrics_path = post_dir / "post_trained_metrics.json"
    reg_out_path = paths.output_root / "benchmarks" / "regression" / "anti_regression_report.json"

    if args.adapter_path:
        probe = probe_hardware()
        if not probe.cuda_available:
            print("[PHASE 8] BLOCKED: Post-trained HF evaluation requires CUDA GPU.")
            return 0
        test_df = pd.read_json(paths.output_root / "datasets" / "test_split.jsonl", lines=True, dtype=str)
        backend = HuggingFaceInferenceBackend(
            base_model_id=configs.post_training.model.base_model_id,
            adapter_path=Path(args.adapter_path),
            revision=configs.post_training.model.model_revision,
        )
        try:
            run_full_evaluation(
                test_df=test_df,
                backend=backend,
                output_dir=post_dir,
                stage_name="post_trained",
                languages=configs.benchmark.languages,
                samples_per_language=args.samples_per_lang,
                dataset_version="v2.0-test-split",
            )
        finally:
            backend.close()

    if not base_metrics_path.is_file() or not post_metrics_path.is_file():
        status_payload = {
            "status": "NOT RUN",
            "baseline_present": base_metrics_path.is_file(),
            "post_trained_present": post_metrics_path.is_file(),
            "note": "Anti-regression comparison requires completed baseline and post-trained model evaluations.",
        }
        (paths.output_root / "benchmarks" / "regression" / "regression_status.json").write_text(
            json.dumps(status_payload, indent=2), encoding="utf-8"
        )
        print("[PHASE 8] NOT RUN: Missing completed baseline or post-trained evaluation JSON.")
        return 0

    base_report = json.loads(base_metrics_path.read_text(encoding="utf-8"))
    post_report = json.loads(post_metrics_path.read_text(encoding="utf-8"))
    reg = compare_base_vs_post_trained(base_report, post_report, configs.benchmark, output_path=reg_out_path)
    print(f"[PHASE 8] Anti-regression report saved: {reg_out_path} (decision={reg['acceptance_decision']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
