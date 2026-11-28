"""CLI Phase 2: Schema validation, quality audit, immutability verification, and leakage-free split."""

from __future__ import annotations

import argparse
import json
import sys

from umkm_post_training.config.loader import load_all_configs, resolve_paths, set_global_seed
from umkm_post_training.data.loaders import load_umkm_primary
from umkm_post_training.data.provenance import verify_immutability
from umkm_post_training.data.quality import run_quality_audit
from umkm_post_training.data.schema import coerce_umkm_numeric, normalize_placeholders, validate_schema
from umkm_post_training.datasets.splitting import entity_aware_split


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate UMKM schema, quality, anomalies, and create leakage-free splits.")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--prefer-raw-xlsx", action="store_true")
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)
    seed = configs.post_training.reproducibility.seed
    set_global_seed(seed)

    df_raw, src = load_umkm_primary(paths.data_root, prefer_raw_xlsx=args.prefer_raw_xlsx)
    schema_res = validate_schema(df_raw)
    if not schema_res.passed:
        raise RuntimeError(f"Schema validation failed: missing={schema_res.missing_columns}")

    clean_df, placeholder_counts = normalize_placeholders(df_raw)
    numeric_df = coerce_umkm_numeric(clean_df)
    quality_report = run_quality_audit(numeric_df, entity_col="id_umkm", placeholder_counts=placeholder_counts)
    quality_report["source_path"] = str(src)
    quality_report["schema_validation"] = schema_res.to_dict()

    backup_manifest = paths.project_root / "backups" / "backup_manifest.json"
    if backup_manifest.is_file():
        quality_report["source_immutability"] = verify_immutability(backup_manifest)

    quality_path = paths.output_root / "data_quality" / "quality_report.json"
    quality_path.write_text(json.dumps(quality_report, indent=2, ensure_ascii=False), encoding="utf-8")

    split = entity_aware_split(clean_df, entity_col="id_umkm", train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=seed)
    split_dir = paths.output_root / "datasets"
    split.train_df.to_json(split_dir / "train_split.jsonl", orient="records", lines=True, force_ascii=False)
    split.val_df.to_json(split_dir / "val_split.jsonl", orient="records", lines=True, force_ascii=False)
    split.test_df.to_json(split_dir / "test_split.jsonl", orient="records", lines=True, force_ascii=False)
    (split_dir / "split_summary.json").write_text(json.dumps(split.summary, indent=2), encoding="utf-8")

    print(f"[PHASE 2] Quality audit saved: {quality_path}")
    print(f"[PHASE 2] Entity split summary: train={split.summary['train_rows']}, val={split.summary['val_rows']}, test={split.summary['test_rows']}")
    print(f"[PHASE 2] Accounting impossibilities flagged: {quality_report['accounting_anomalies']['rows_with_accounting_impossibility']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
