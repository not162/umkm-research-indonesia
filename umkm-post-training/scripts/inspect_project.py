"""CLI Phase 0 & 1: Environment validation, recursive discovery, and dataset manifest generation."""

from __future__ import annotations

import argparse
import json
import sys

from umkm_post_training.config.loader import (
    CANONICAL_PHASES,
    load_all_configs,
    resolve_paths,
    set_global_seed,
    validate_environment,
)
from umkm_post_training.config.validator import validate_canonical_toc
from umkm_post_training.data.discovery import discover_research_files
from umkm_post_training.data.loaders import load_supporting_datasets, load_umkm_primary
from umkm_post_training.data.manifest import build_dataset_entry, build_dataset_manifest, save_manifest
from umkm_post_training.data.provenance import ProvenanceTier, build_provenance_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect UMKM research workspace and build Phase 1 manifest.")
    parser.add_argument("--data-root", type=str, default=None, help="Override UMKM_DATA_ROOT.")
    parser.add_argument("--output-root", type=str, default=None, help="Override UMKM_OUTPUT_ROOT.")
    parser.add_argument("--include-large-synthetic", action="store_true", help="Also load 150k-row synthetic_umkm_data.xlsx.")
    parser.add_argument("--prefer-raw-xlsx", action="store_true", help="Load dataset_umkm.xlsx instead of cleaned CSV.")
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)

    set_global_seed(configs.post_training.reproducibility.seed, configs.post_training.reproducibility.deterministic_cudnn)
    validate_canonical_toc(CANONICAL_PHASES)

    env_report = validate_environment()
    env_path = paths.output_root / "logs" / "env_validation.json"
    env_path.write_text(json.dumps(env_report, indent=2), encoding="utf-8")

    discovered = discover_research_files(paths.data_root)
    dataset_entries: dict[str, dict] = {}

    df_primary, primary_src = load_umkm_primary(
        paths.data_root,
        prefer_raw_xlsx=args.prefer_raw_xlsx,
        allow_gspread_fallback=(paths.execution_mode.value == "colab"),
    )
    dataset_entries["primary_umkm"] = build_dataset_entry(
        source_id="primary_umkm",
        file_path=primary_src,
        df=df_primary,
        dataset_version="v2.0-audited",
        provenance=build_provenance_record(
            source_id="primary_umkm",
            tier=ProvenanceTier.RAW_TABULAR,
            source_path=str(primary_src),
            notes="Read-only primary UMKM dataset",
        ),
    )

    supporting = load_supporting_datasets(paths.data_root, include_large_synthetic=args.include_large_synthetic)
    for key, sdf in supporting.items():
        fname_map = {
            "pondok_gede_sales": "dataset_penjualan_umkm_pondok_gede_2024_2025.xlsx",
            "promosi_sales": "dataset_penjualan_promosi_umkm.xlsx",
            "success_survey": "umkm_success_prediction_with_success.xlsx",
            "synthetic_umkm_data": "synthetic_umkm_data.xlsx",
        }
        fpath = paths.data_root / fname_map[key]
        dataset_entries[key] = build_dataset_entry(
            source_id=key,
            file_path=fpath,
            df=sdf,
            dataset_version="v1.0-supporting",
            provenance=build_provenance_record(
                source_id=key,
                tier=ProvenanceTier.RAW_TABULAR,
                source_path=str(fpath),
                notes="Supporting UMKM Excel source",
            ),
        )

    manifest = build_dataset_manifest(
        dataset_entries=dataset_entries,
        discovered_files=discovered,
        data_root=str(paths.data_root),
    )
    manifest_out = save_manifest(manifest, paths.output_root / "manifests" / "dataset_manifest.json")

    print(f"[PHASE 0-1] Mode={paths.execution_mode.value} | Discovered={len(discovered)} files")
    print(f"[PHASE 0-1] Env report: {env_path}")
    print(f"[PHASE 0-1] Manifest saved: {manifest_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
