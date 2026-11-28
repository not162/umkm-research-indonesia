# Experiment Protocol (Phase 0-9)

## 1. Scientific Integrity Rules
1. **Zero Simulated Results**: Every baseline and post-trained score must originate from actual inference (`local_hf` on Colab T4 or authorized `groq` API). Unexecuted GPU stages are reported strictly as `NOT RUN` or `BLOCKED`.
2. **Immutable Sources**: Original datasets (`dataset_umkm.xlsx`, `cleaned_umkm_dataset.csv`, supporting `.xlsx` files) are never modified in place and are verified via SHA-256 checksums (`backups/backup_manifest.json`).
3. **Zero Data Leakage**: Splits (`80% train / 10% val / 10% test`) are constructed at the `id_umkm` entity level after normalizing `"unknown"` placeholders to `NaN`, ensuring zero intersection between training/DPO/recursive data and evaluation benchmarks.
4. **Provenance Separation**: Human-generated (`human_preferences.jsonl`), human-reviewed (`approved_by_human`), and programmatic/synthetic records (`synthetic_preferences.jsonl`) are tracked separately.

## 2. Phase Workflow
- **Baseline (Phase 3)**: Evaluate base `Qwen/Qwen2.5-1.5B-Instruct` on held-out `test_split.jsonl` across Financial Reasoning, Numerical Accuracy, Business Logic, Instruction Following, Mathematics, Safety, General Capability, and 4 languages (`indonesia`, `english`, `sunda`, `jawa`). Store raw predictions and references.
- **SFT & DPO Preparation (Phase 4-5)**: Build independent per-language SFT JSONLs (`indonesia`, `english`, `sunda`, `jawa`) from `train_split.jsonl`, validate token lengths against `max_seq_length=512`, and construct DPO pairs contrasting accurate accounting reasoning against failure traps.
- **Recursive Learning (Phase 6)**: Scan failures, classify root causes, generate corrective pairs flagged `pending_human_review`, apply human review decisions, and freeze immutable versions (`v1`, `v2`, ...).
- **Training (Phase 7)**: Run `run_hardware_preflight` on Colab T4 before loading weights. Run `--smoke-test` (`max_steps=2`) before full epoch execution.
- **Anti-Regression (Phase 8)**: Compare empirical Base vs Post-Trained scores across every capability and language with 95% bootstrap confidence intervals. Safety tolerance is strictly `0.00` (zero safety degradation permitted).
