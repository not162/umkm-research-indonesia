"""Dataset splitting, multilingual SFT construction, DPO preferences, and token auditing."""

from umkm_post_training.datasets.preference import (
    build_dpo_preferences,
    export_preference_datasets,
    load_human_aligned_records,
    validate_preference_pairs,
)
from umkm_post_training.datasets.sft import (
    build_sft_dataset_for_language,
    export_multilingual_sft,
    validate_sft_records,
)
from umkm_post_training.datasets.splitting import (
    DatasetSplit,
    entity_aware_split,
    verify_zero_leakage,
)
from umkm_post_training.datasets.tokenization import (
    audit_token_lengths,
    load_tokenizer_or_fallback,
)

__all__ = [
    "DatasetSplit",
    "audit_token_lengths",
    "build_dpo_preferences",
    "build_sft_dataset_for_language",
    "entity_aware_split",
    "export_multilingual_sft",
    "export_preference_datasets",
    "load_human_aligned_records",
    "load_tokenizer_or_fallback",
    "validate_preference_pairs",
    "validate_sft_records",
    "verify_zero_leakage",
]
