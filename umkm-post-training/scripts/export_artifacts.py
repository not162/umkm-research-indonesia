"""CLI Phase 9: Export truthful Model Card, Dataset Card, Research Report, and Reproducibility Audit."""

from __future__ import annotations

import argparse
import sys

from umkm_post_training.config.loader import load_all_configs, resolve_paths
from umkm_post_training.reporting.dataset_card import generate_dataset_card
from umkm_post_training.reporting.model_card import generate_model_card
from umkm_post_training.reporting.research_report import generate_research_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Phase 9 research artifacts without fabricated scores.")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)

    out = paths.output_root
    model_card = generate_model_card(
        post_config=configs.post_training,
        output_path=out / "model_card" / "model_card.md",
        baseline_metrics_path=out / "benchmarks" / "baseline" / "baseline_metrics.json",
        post_metrics_path=out / "benchmarks" / "post_training" / "post_trained_metrics.json",
        regression_report_path=out / "benchmarks" / "regression" / "anti_regression_report.json",
        training_summary_path=out / "training" / "sft_training_summary.json",
    )

    dataset_card = generate_dataset_card(
        output_path=out / "reports" / "dataset_card.md",
        manifest_path=out / "manifests" / "dataset_manifest.json",
        quality_report_path=out / "data_quality" / "quality_report.json",
        split_summary_path=out / "datasets" / "split_summary.json",
        sft_summary_path=out / "datasets" / "sft_summary.json",
        preference_manifest_path=out / "preference" / "preference_manifest.json",
        recursive_manifest_path=out / "recursive_learning" / "recursive_versions_manifest.json",
    )

    report_md, audit_json = generate_research_report(
        output_md_path=out / "reports" / "research_report.md",
        audit_json_path=out / "reports" / "reproducibility_audit.json",
        artifact_paths={
            "env_validation": out / "logs" / "env_validation.json",
            "manifest": out / "manifests" / "dataset_manifest.json",
            "quality": out / "data_quality" / "quality_report.json",
            "sft_summary": out / "datasets" / "sft_summary.json",
            "preference_manifest": out / "preference" / "preference_manifest.json",
            "recursive_manifest": out / "recursive_learning" / "recursive_versions_manifest.json",
            "preflight": out / "training" / "preflight_report.json",
            "baseline": out / "benchmarks" / "baseline" / "baseline_metrics.json",
            "post_trained": out / "benchmarks" / "post_training" / "post_trained_metrics.json",
            "regression": out / "benchmarks" / "regression" / "anti_regression_report.json",
        },
    )

    print(f"[PHASE 9] Exported Model Card: {model_card}")
    print(f"[PHASE 9] Exported Dataset Card: {dataset_card}")
    print(f"[PHASE 9] Exported Research Report: {report_md}")
    print(f"[PHASE 9] Exported Reproducibility Audit: {audit_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
