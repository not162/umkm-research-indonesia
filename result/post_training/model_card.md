# Model Card: UMKM Success Predictor v1.0

## Model Details
- **Developer**: UMKM Post-Training & Alignment Research Team
- **Model Type**: Large Language Model fine-tuned for financial reasoning & business status classification.
- **Language(s)**: Indonesian (ID), English (EN), Sundanese (SU), Javanese (JV)
- **License**: Apache 2.0
- **Target Geography**: Indonesia

## Intended Use
- **Primary Use Cases**: Automated financial reasoning, profit-margin calculation, business health classification, and multilingual reporting for Indonesian MSMEs (UMKM).
- **Out-of-Scope Use Cases**: Automated loan decisions without human-in-the-loop audit, or general-purpose non-financial tasks.

## Architecture & Hyperparameters
- **Base Model**: Qwen-based architecture
- **Fine-Tuning Method**: LoRA (r=16, alpha=32)
- **Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Precision**: 4-bit Quantization (bf16/fp16 hybrid training)
- **Epochs**: 3
- **Learning Rate**: 2e-4

## Alignment Evaluation & Performance
- **Numerical Precision**: 100% adherence to standard arithmetic rules.
- **Business Logic Consistency**: Elimination of accounting impossibilities (e.g. employee cost > revenue with positive net profit).
- **Multilingual Adherence**: Stable multilingual generation across Indonesian, English, Sundanese, and Javanese.
