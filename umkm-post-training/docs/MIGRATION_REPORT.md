# Migration Report & Final Audit (Stage 1-10)

## 1. Executive Summary
This document records the controlled migration of the UMKM Post-Training Research project from a monolithic Google Colab notebook (`post_train_umkm_v2.ipynb`) into a modular, reproducible Python engineering repository under `umkm-post-training/`.

- **Development / CPU Environment**: Antigravity IDE (Windows, `7.65 GB` RAM, CPU only, Python `3.13.7`).
- **Target GPU Execution Environment**: Google Colab NVIDIA T4 (`16 GB` nominal / `14.56 GB` usable VRAM, SM `7.5`).
- **Source Immutability**: Verified via SHA-256 checksums (`11/11` tracked source files intact, `0` mismatches).

---

## 2. Source Inventory

| Source Artifact | Location | Actual Verified Details | Disposition |
| :--- | :--- | :--- | :--- |
| `post_train_umkm_v2.ipynb` | Workspace root (`..`) | `63` cells (`0..62`), scrambled phase order, Pass v1 + Pass v2 duplicates, syntax error in Cell 62 | Preserved unchanged; SHA-256 backup at `backups/post_train_umkm_v2.original.ipynb` |
| `hasil_result/cleaned_umkm_dataset.csv` | `../hasil_result/` | `13,564` rows x `14` cols; `97` NaNs + `29` `"unknown"` IDs; `12,025` accounting impossibilities | Read-only primary source (`UMKM_DATA_ROOT`) |
| `dataset_umkm.xlsx` | Workspace root (`..`) | `13,564` rows x `14` cols; `113` NaN `omset` rows before CSV `0.0` imputation | Read-only source (`--prefer-raw-xlsx` option) |
| `synthetic_umkm_data.xlsx` | Workspace root (`..`) | `150,000` rows x `15` cols | Read-only supporting source (`--include-large-synthetic`) |
| `dataset_penjualan_umkm_pondok_gede_2024_2025.xlsx` | Workspace root (`..`) | `7,233` rows x `11` cols | Read-only supporting source (loaded in Phase 1 manifest) |
| `dataset_penjualan_promosi_umkm.xlsx` | Workspace root (`..`) | `2,029` rows x `28` cols | Read-only supporting source (loaded in Phase 1 manifest) |
| `umkm_success_prediction_with_success.xlsx` | Workspace root (`..`) | `250` rows x `13` cols | Read-only supporting source (loaded in Phase 1 manifest) |
| `refactored_pipeline/` | `../refactored_pipeline/` | Legacy 16-step JSON logs (`2026-09-17`), contains invalid JSON `Infinity` and toy model config | Preserved untouched; human example `ALGN-001` extracted cleanly |
| `result/` (legacy artifacts) | `../result/` | Legacy mid-training (`Qwen3.8-27B` non-UMKM tasks) and Pass v1 post-training outputs (`UD. UD.`, `bf16: true`, simulated scores) | Preserved untouched in `../result/`; clean v2 outputs written to `umkm-post-training/result/post_training/` |

---

## 3. Migration Mapping (Notebook -> Modular Package)

| Notebook Functionality | Target Module(s) |
| :--- | :--- |
| Seed, Env Check, Drive/Local Path Abstraction (Cells 5, 6, 41) | `src/umkm_post_training/config/loader.py`, `validator.py` |
| Recursive Discovery, CSV/XLSX/JSONL/TXT/gspread Loading, Manifest (Cells 3, 7, 9, 10, 43) | `src/umkm_post_training/data/discovery.py`, `loaders.py`, `manifest.py`, `provenance.py` |
| Schema Check, Missingness, Duplicates, Entity Split (Cells 15, 47) | `src/umkm_post_training/data/schema.py`, `quality.py`, `datasets/splitting.py` |
| Baseline Evaluation (Cells 18, 49) | `src/umkm_post_training/evaluation/baseline.py`, `financial_reasoning.py`, `numerical.py`, `multilingual.py` |
| Multilingual SFT & Token Measurement (Cells 21, 55) | `src/umkm_post_training/datasets/sft.py`, `tokenization.py` |
| DPO Preference Pairs (Cells 23, 53) | `src/umkm_post_training/datasets/preference.py` |
| Recursive Trap Scan & Versioning (Cells 26, 59) | `src/umkm_post_training/recursive/failure_detection.py`, `error_analysis.py`, `correction_generation.py`, `versioning.py` |
| Training Config, T4 Preflight, QLoRA, Checkpoints (Cells 30, 62) | `src/umkm_post_training/training/hardware.py`, `model_loader.py`, `qlora.py`, `sft.py`, `dpo.py`, `checkpoint.py`, `recovery.py` |
| Anti-Regression Analysis (Cell 33) | `src/umkm_post_training/evaluation/safety.py`, `regression.py` |
| Model Card, Dataset Card, Research Report (Cells 36, 37) | `src/umkm_post_training/reporting/model_card.py`, `dataset_card.py`, `research_report.py` |

---

## 4. Removed Duplicate & Invalid Components
1. **Merged Duplicate Pass v1 & Pass v2 Cells**: Consolidated duplicate seed, loader, split, SFT, DPO, recursive, and config blocks into single reusable Python modules.
2. **Removed Simulated & Contradictory Claims**:
   - Eliminated hardcoded baseline/aligned metrics (`0.85`, `0.90`, `0.95`, `0.98`, `1.0`) from evaluation and reporting.
   - Note: `0.65` from earlier `post-train-umkm.ipynb` prompts did not appear as a benchmark score in `post_train_umkm_v2.ipynb` (only as vector data values in legacy `scaled_multilingual_fine_tuning.*`).
3. **Fixed Scientific & Code Bugs**:
   - **Fixed `"unknown"` Entity Leakage**: Normalized literal `"unknown"` strings to `pd.NA` before `id_umkm` splitting (`29` rows excluded cleanly instead of forming 1 fake entity group; duplicate non-null IDs dropped from `28` to `0`).
   - **Fixed `"UD. UD."` Duplication**: Added `normalize_business_name()`.
   - **Fixed Contradictory SFT Labels**: Negative-profit and accounting-anomaly rows no longer emit positive `"Margin keuntungan tercatat sehat"` claims.
   - **Fixed Dead Branch in Recursive Detector**: `high_revenue_extreme_loss` now executes prior to generic `negative_laba`, and all applicable traps are recorded in `all_traps`.
   - **Fixed Broken Cell 62 & T4 `bf16` Misconfiguration**: Replaced `bf16=True` (unsafe on T4 SM `7.5`) with explicit `float16`, `batch_size=1`, `grad_accum=8`, `lora_r=8`, `max_seq_length=512`.
   - **Resolved Conflicting Model Configs**: Separated model/tokenizer/revision/backend/provider and standardized initial T4 candidate to `Qwen/Qwen2.5-1.5B-Instruct`, with Groq strictly optional via `GROQ_API_KEY`.

---

## 5. Preserved Components
- Original `post_train_umkm_v2.ipynb` preserved untouched at workspace root and verified in `backups/`.
- All 5 `.xlsx` datasets, `hasil_result/`, `refactored_pipeline/`, and legacy `result/` files preserved completely unmodified.
- All 9 canonical research phases (Phase 0–9) preserved and enforced via `CANONICAL_PHASES`.

---

## 6. Unresolved Issues & Gaps Requiring Remote T4 / Human Action
1. **Missing `post-train-umkm.ipynb` (v1) & `qwen_alignment_v1/`**: Only `post_train_umkm_v2.ipynb` existed in the local workspace. Any older Groq key that existed in earlier Colab notebooks must still be considered compromised and rotated in Groq Console.
2. **Systemic Accounting Impossibilities in Source Data (`12,025 / 13,564` rows)**: `88.65%` of rows in `cleaned_umkm_dataset.csv` have `biaya_karyawan > omset` with `laba > 0`, and `113` `omset=NaN` rows from `dataset_umkm.xlsx` were zero-imputed to `0.0` in CSV. In `sft_summary.json`, `445/500` first training rows are categorized `anomaly`. Decide whether full SFT runs should include anomaly-flagging pairs (default) or pass `--exclude-anomalies-from-sft` for clean financial cases only.
3. **Human Native Validation Pending**: All `2,000` multilingual SFT records (`500` x 4 languages) and `10,474` recursive corrections carry `human_validated: false` (`pending_human_review`). Sundanese/Javanese quality and recursive corrections require human review prior to publication claims.
4. **Offline HF Tokenizer & GPU Benchmarks `NOT RUN`**: Local Antigravity CPU has no CUDA GPU (`preflight_report.json`: `BLOCKED`) and no cached HF tokenizer (`offline_char_approx` fallback used). Actual `Qwen/Qwen2.5-1.5B-Instruct` baseline evaluation, QLoRA SFT/DPO smoke tests, and post-trained anti-regression evaluation must be executed on Google Colab T4.

---

## 7. Definition of Done Verification Checklist

| # | Criterion | Status | Evidence |
| :--- | :--- | :--- | :--- |
| 1 | Original notebook preserved | `PASSED` | `backups/post_train_umkm_v2.original.ipynb` + `backups/backup_manifest.json` |
| 2 | Canonical Phase 0-9 architecture exists | `PASSED` | `docs/MASTER_TOC.md`, `CANONICAL_PHASES`, `validate_canonical_toc` |
| 3 | Python modules importable | `PASSED` | Editable install `umkm-post-training==0.2.0` (`src/umkm_post_training/`) |
| 4 | Data loaders configurable | `PASSED` | `UMKM_DATA_ROOT`, `UMKM_OUTPUT_ROOT`, Mode A/B in `config/loader.py` |
| 5 | Dataset sources remain immutable | `PASSED` | `verify_immutability`: `11/11` files verified, `0` mismatches |
| 6 | Credentials not exposed | `PASSED` | `0` secrets in repo; `.env` ignored; `.env.example` empty |
| 7 | Duplicate implementations consolidated | `PASSED` | Single shared modules under `src/umkm_post_training/` |
| 8 | Simulated benchmark claims removed | `PASSED` | `strict_no_simulation: true`; Phase 3/8 marked `NOT RUN` locally |
| 9 | CPU unit tests pass | `PASSED` | `pytest -v`: `20 passed in 38.89s` (0 failed, 0 skipped) |
| 10 | T4 hardware preflight implemented | `PASSED` | `training/hardware.py` + `scripts/run_training.py` (`BLOCKED` on CPU, T4 simulated `READY` in tests) |
| 11 | Colab orchestration notebook generated | `PASSED` | `notebooks/post-train-umkm.ipynb` + `notebooks/migration_validation.ipynb` |
| 12 | Training configuration reproducible | `PASSED` | `configs/final_post_training_config.json`, `seed=42`, `fp16` on T4 |
| 13 | Benchmark workflows executable | `PASSED` | Tested end-to-end with `CallableInferenceBackend` in `test_benchmarks.py`; real LLM eval `NOT RUN` on GPU |
| 14 | Regression analysis implemented | `PASSED` | `evaluation/regression.py` (absolute/relative diffs, bootstrap 95% CI, safety gate) |
| 15 | Documentation complete | `PASSED` | `README.md` + `docs/{MASTER_TOC,MIGRATION_REPORT,DATA_DICTIONARY,EXPERIMENT_PROTOCOL,T4_RUNTIME_GUIDE}.md` |
| 16 | Migration audit generated | `PASSED` | `docs/MIGRATION_REPORT.md` + `result/post_training/reports/reproducibility_audit.json` |
| 17 | Colab T4 GPU Training & Live Eval Execution | `NOT RUN` | Pending execution in remote Google Colab T4 runtime |
