# Google Colab NVIDIA T4 Runtime Guide

## 1. Hardware Constraints & Compatibility
- **Target GPU**: Google Colab NVIDIA T4 (`16 GB` nominal VRAM; `14.56 GB` usable VRAM observed in `env_specs.json`).
- **Compute Capability**: Turing `SM 7.5`. **Native `bfloat16` is NOT supported on T4** (Ampere `SM >= 8.0` is required). Always use `bnb_4bit_compute_dtype = "float16"` and `fp16 = True` on T4.
- **System RAM**: Colab free tier typically provides `~12.67 GB` RAM; avoid loading `synthetic_umkm_data.xlsx` (150k rows) simultaneously with LLM weights.

## 2. Initial Experimental QLoRA Defaults (`configs/final_post_training_config.json`)
- Base model: `Qwen/Qwen2.5-1.5B-Instruct` (1.5B params; safe within single-T4 `3.5B` 4-bit ceiling)
- Quantization: `load_in_4bit = true`, `bnb_4bit_quant_type = "nf4"`, `bnb_4bit_use_double_quant = true`, `bnb_4bit_compute_dtype = "float16"`
- Batching: `per_device_train_batch_size = 1`, `gradient_accumulation_steps = 8`, `gradient_checkpointing = true`, `max_seq_length = 512`
- LoRA: `r = 8`, `lora_alpha = 16`, `lora_dropout = 0.05`
- Optimizer: `paged_adamw_8bit`, `seed = 42`

> Models >= 7B (and legacy references like `Qwen3.8-27B` or `32B`) exceed single-T4 memory ceilings and are automatically **BLOCKED** by `run_hardware_preflight()` rather than silently downgraded.

## 3. Synchronizing Antigravity IDE <-> Google Colab
1. Develop and validate data/unit tests locally in Antigravity IDE (`UMKM_EXECUTION_MODE=antigravity`).
2. Sync code (`src/`, `configs/`, `scripts/`, `notebooks/`, `pyproject.toml`, `requirements-colab.txt`) to Google Drive (`/content/drive/MyDrive/umkm-research/umkm-post-training/`) or via an authorized Git repository (never commit `.env`, `.xlsx`, or `checkpoints/`).
3. In Colab T4 runtime, open `notebooks/post-train-umkm.ipynb`, mount Drive, install `requirements-colab.txt` + `pip install -e . --no-deps`, and run:
   - `python scripts/run_training.py --stage preflight`
   - `python scripts/run_training.py --stage sft --execute --smoke-test`
   - `python scripts/run_training.py --stage sft --execute` (only after smoke test passes)

## 4. OOM Recovery & Checkpoint Resume
- If CUDA OOM occurs, `training/recovery.py` preserves checkpoints and recommends reducing `max_seq_length` (`512 -> 256`) or `lora.r` (`8 -> 4`), or running sequential model load/unload (`unload_model_resources()`).
- To resume an interrupted Colab session, keep `UMKM_CHECKPOINT_ROOT` pointing to Google Drive (`result/post_training/checkpoints`); `run_sft_training()` automatically detects and resumes from the highest-step valid checkpoint.
