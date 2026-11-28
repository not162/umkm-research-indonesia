# Canonical Master Table of Contents (Phase 0-9)

This document is the single authoritative Table of Contents for the **UMKM Post-Training Research Pipeline**.

## PHASE 0 — Research Governance Setup
- **Sprint 0.1**: Research Configuration (`configs/*.json`, `src/umkm_post_training/config/loader.py`)
- **Sprint 0.2**: Environment Validation (`validate_environment`, `scripts/inspect_project.py`)
- **Sprint 0.3**: Reproducibility Standardization (`set_global_seed(42)`, deterministic cuDNN)
- **Sprint 0.4**: Canonical TOC Management (`CANONICAL_PHASES`, `validate_canonical_toc`)

## PHASE 1 — Data Integration & Manifest Discovery
- **Sprint 1.1**: Recursive File Discovery (`data/discovery.py`)
- **Sprint 1.2**: UMKM Dataset Integration (`data/loaders.py:load_umkm_primary`)
- **Sprint 1.3**: Supporting Dataset Integration (`data/loaders.py:load_supporting_datasets`)
- **Sprint 1.4**: Schema and Provenance Mapping (`data/schema.py`, `data/provenance.py`)
- **Sprint 1.5**: Dataset Manifest Generation (`data/manifest.py`, `scripts/inspect_project.py`)

## PHASE 2 — Data Quality & Provenance Validation
- **Sprint 2.1**: Schema Validation (`data/schema.py:validate_schema`)
- **Sprint 2.2**: Missing Value Analysis (`data/quality.py:analyze_missingness`, no naive imputation)
- **Sprint 2.3**: Duplicate Detection (`data/quality.py:detect_duplicates`, after `"unknown"` normalization)
- **Sprint 2.4**: Data Leakage Detection (`datasets/splitting.py:verify_zero_leakage`)
- **Sprint 2.5**: Provenance Validation (`data/provenance.py:verify_immutability`)

## PHASE 3 — Capability Evaluation & Baseline Benchmark
- **Sprint 3.1**: Base Model Configuration (`training/model_loader.py`, `evaluation/baseline.py`)
- **Sprint 3.2**: Financial Reasoning (`evaluation/financial_reasoning.py`)
- **Sprint 3.3**: Numerical Accuracy (`evaluation/numerical.py`)
- **Sprint 3.4**: Business Logic (`evaluation/financial_reasoning.py`)
- **Sprint 3.5**: Instruction Following (`evaluation/financial_reasoning.py`)
- **Sprint 3.6**: Multilingual Benchmark (`evaluation/multilingual.py`)
- **Sprint 3.7**: Baseline Archiving (`scripts/run_baseline.py` -> `result/post_training/benchmarks/baseline/`)

## PHASE 4 — Supervised Fine-Tuning Dataset Construction
- **Sprint 4.1**: Multilingual Preparation (`configs/language_config.json`)
- **Sprint 4.2**: Indonesian Processing (`datasets/sft.py`)
- **Sprint 4.3**: English Processing (`datasets/sft.py`)
- **Sprint 4.4**: Sundanese Processing (`datasets/sft.py`)
- **Sprint 4.5**: Javanese Processing (`datasets/sft.py`)
- **Sprint 4.6**: Group-Aware Splitting (`datasets/splitting.py:entity_aware_split`)
- **Sprint 4.7**: Token Validation (`datasets/tokenization.py:audit_token_lengths`)
- **Sprint 4.8**: SFT Export (`scripts/prepare_sft.py` -> `result/post_training/datasets/{lang}/`)

## PHASE 5 — Human Preference Alignment Preparation
- **Sprint 5.1**: Human Preference Integration (`datasets/preference.py:load_human_aligned_records`)
- **Sprint 5.2**: Synthetic Preference Separation (`human_preferences.jsonl` vs `synthetic_preferences.jsonl`)
- **Sprint 5.3**: Chosen/Rejected Construction (`datasets/preference.py:build_dpo_preferences`)
- **Sprint 5.4**: Preference Quality Validation (`datasets/preference.py:validate_preference_pairs`)
- **Sprint 5.5**: DPO Preparation (`result/post_training/preference/dpo_preference_pairs.jsonl`)

## PHASE 6 — Recursive Learning & Failure Analysis
- **Sprint 6.1**: Failure Detection (`recursive/failure_detection.py`)
- **Sprint 6.2**: Error Classification (`recursive/error_analysis.py`)
- **Sprint 6.3**: Root Cause Analysis (`recursive/error_analysis.py`)
- **Sprint 6.4**: Corrective Data Generation (`recursive/correction_generation.py`)
- **Sprint 6.5**: Human Review (`recursive/correction_generation.py:apply_human_review_decisions`)
- **Sprint 6.6**: Dataset Versioning (`recursive/versioning.py`)
- **Sprint 6.7**: Iterative Evaluation (`scripts/prepare_sft.py`, `scripts/run_evaluation.py`)

## PHASE 7 — Centralized Training Configuration & Execution Preflight
- **Sprint 7.1**: Model-Independent Configuration (`configs/final_post_training_config.json`, `training/model_loader.py`)
- **Sprint 7.2**: Configuration JSON (`config/validator.py`)
- **Sprint 7.3**: Model/Tokenizer Compatibility (`training/model_loader.py:check_tokenizer_compatibility`)
- **Sprint 7.4**: LoRA/QLoRA Configuration (`training/qlora.py`)
- **Sprint 7.5**: Colab Hardware Preflight (`training/hardware.py:run_hardware_preflight`)
- **Sprint 7.6**: Training Readiness (`scripts/run_training.py`)

## PHASE 8 — Anti-Regression Benchmark & Regression Analysis
- **Sprint 8.1**: Base vs Post-Trained Evaluation (`evaluation/regression.py`)
- **Sprint 8.2**: General Capability Preservation (`evaluation/financial_reasoning.py:build_general_capability_items`)
- **Sprint 8.3**: Mathematical Regression (`evaluation/numerical.py:build_math_benchmark_items`)
- **Sprint 8.4**: Safety Regression (`evaluation/safety.py`)
- **Sprint 8.5**: Multilingual Regression (`evaluation/multilingual.py`)
- **Sprint 8.6**: Performance Degradation (`evaluation/regression.py:bootstrap_difference_ci`)
- **Sprint 8.7**: Acceptance Criteria (`scripts/run_evaluation.py`)

## PHASE 9 — Research Finalization & Artifact Export
- **Sprint 9.1**: Benchmark Consolidation (`scripts/export_artifacts.py`)
- **Sprint 9.2**: Model Card (`reporting/model_card.py`)
- **Sprint 9.3**: Dataset Card (`reporting/dataset_card.py`)
- **Sprint 9.4**: Research Report (`reporting/research_report.py`)
- **Sprint 9.5**: Reproducibility Audit (`result/post_training/reports/reproducibility_audit.json`)
- **Sprint 9.6**: Artifact Export (`result/post_training/`)
- **Sprint 9.7**: Final Completion Report (`docs/MIGRATION_REPORT.md`)
