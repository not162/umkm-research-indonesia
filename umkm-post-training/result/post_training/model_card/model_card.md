# Model Card: UMKM Post-Training & Alignment Predictor (v2.0)

- **Generated At (UTC)**: 2026-11-28T01:53:53.601827+00:00
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (`revision=main`)
- **Tokenizer**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Training Backend**: `trl` | **Inference Provider**: `local_hf`
- **Target Execution Hardware**: Google Colab NVIDIA T4 (16 GB nominal VRAM)
- **Languages**: Indonesian (`id`), English (`en`), Sundanese (`su`), Javanese (`jv`)
- **License**: Apache-2.0

## Training & Quantization Configuration (Initial Experimental Defaults)
- **Method**: `qlora` (`load_in_4bit=True`, `quant_type=nf4`, `double_quant=True`, `compute_dtype=float16`)
- **LoRA**: `r=8`, `lora_alpha=16`, `lora_dropout=0.05`
- **Batching**: `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_seq_length=512`, `gradient_checkpointing=True`
- **Optimizer / Seed**: `paged_adamw_8bit`, `lr=0.0002`, `seed=42`

## Execution & Evaluation Status
- **GPU Training Status**: `NOT RUN`
- **Baseline Evaluation Status**: `NOT RUN`
- **Post-Trained Evaluation Status**: `NOT RUN`
- **Anti-Regression Gate**: `NOT RUN`

## Baseline Evaluation Scores
- `NOT RUN` (awaiting real model inference on Colab T4 or authorized API).

## Intended Use & Limitations
- Intended for Indonesian MSME (UMKM) financial reasoning, profit-margin arithmetic, and accounting anomaly flagging.
- Out-of-scope: fully automated loan underwriting without human audit.
- Regional language outputs (Sundanese/Javanese) require native human validation before claiming production fluency.
