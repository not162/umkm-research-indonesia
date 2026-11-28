"""CLI Phase 4, 5, 6: Prepare multilingual SFT, DPO preferences, and recursive corrections."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from umkm_post_training.config.loader import load_all_configs, resolve_paths, set_global_seed
from umkm_post_training.datasets.preference import export_preference_datasets
from umkm_post_training.datasets.sft import export_multilingual_sft
from umkm_post_training.datasets.tokenization import audit_token_lengths, load_tokenizer_or_fallback
from umkm_post_training.recursive.correction_generation import generate_corrective_pairs
from umkm_post_training.recursive.error_analysis import analyze_error_taxonomy
from umkm_post_training.recursive.failure_detection import detect_dataframe_logic_traps
from umkm_post_training.recursive.versioning import export_versioned_corrections


def _next_version_tag(rec_dir: Path) -> tuple[str, str | None]:
    manifest_file = rec_dir / "recursive_versions_manifest.json"
    if not manifest_file.is_file():
        return "v1", None
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    versions = data.get("versions", [])
    if not versions:
        return "v1", None
    parent = versions[-1]["version_tag"]
    return f"v{len(versions) + 1}", parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Phase 4 SFT, Phase 5 DPO, and Phase 6 recursive datasets.")
    parser.add_argument("--sft-samples", type=int, default=500)
    parser.add_argument("--dpo-samples", type=int, default=300)
    parser.add_argument("--exclude-anomalies-from-sft", action="store_true")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)
    set_global_seed(configs.post_training.reproducibility.seed)

    train_split_path = paths.output_root / "datasets" / "train_split.jsonl"
    if not train_split_path.is_file():
        raise FileNotFoundError(f"Train split missing at {train_split_path}. Run validate_data.py first.")
    train_df = pd.read_json(train_split_path, lines=True, dtype=str)

    # Phase 4: Multilingual SFT + Token audit
    sft_summary = export_multilingual_sft(
        train_df=train_df,
        output_root=paths.output_root,
        language_config=configs.language,
        max_samples_per_language=args.sft_samples,
        include_anomalies=not args.exclude_anomalies_from_sft,
    )
    (paths.output_root / "datasets" / "sft_summary.json").write_text(
        json.dumps(sft_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    encode_fn, tok_mode = load_tokenizer_or_fallback(
        tokenizer_id=configs.post_training.model.tokenizer_id,
        model_revision=configs.post_training.model.model_revision,
        trust_remote_code=configs.post_training.model.trust_remote_code,
        local_files_only=True,
    )
    token_audits: dict[str, dict] = {}
    for lang, info in sft_summary.items():
        recs = [json.loads(line) for line in Path(info["file_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        token_audits[lang] = audit_token_lengths(
            recs,
            encode_fn=encode_fn,
            max_seq_length=configs.post_training.training.max_seq_length,
            measurement_mode=tok_mode,
        )
    (paths.output_root / "datasets" / "token_audit.json").write_text(
        json.dumps(token_audits, indent=2), encoding="utf-8"
    )

    # Phase 5: DPO Preference Preparation
    pref_manifest = export_preference_datasets(
        train_df=train_df,
        data_root=paths.data_root,
        output_root=paths.output_root,
        max_synthetic_pairs=args.dpo_samples,
    )

    # Phase 6: Recursive Trap Detection & Versioned Export
    rec_dir = paths.output_root / "recursive_learning"
    findings = detect_dataframe_logic_traps(train_df)
    taxonomy = analyze_error_taxonomy(findings, total_scanned=len(train_df))
    (rec_dir / "error_taxonomy.json").write_text(json.dumps(taxonomy, indent=2, ensure_ascii=False), encoding="utf-8")

    pairs = generate_corrective_pairs(findings)
    version_tag, parent_tag = _next_version_tag(rec_dir)
    rec_entry = export_versioned_corrections(
        pairs=pairs,
        output_dir=rec_dir,
        version_tag=version_tag,
        parent_version=parent_tag,
        taxonomy_summary=taxonomy,
    )

    print(f"[PHASE 4] SFT exported for languages: {list(sft_summary.keys())} (tokenizer={tok_mode})")
    print(f"[PHASE 5] DPO pairs exported: {pref_manifest['validation']['total_pairs']}")
    print(f"[PHASE 6] Recursive corrections ({version_tag}) exported: {rec_entry['record_count']} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
