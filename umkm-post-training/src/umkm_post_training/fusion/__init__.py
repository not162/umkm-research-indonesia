"""Multi-source UMKM data fusion, Shannon entropy analysis, and noise injection."""

from umkm_post_training.fusion.data_fusion import (
    build_channel_fusion_priors,
    fuse_umkm_sources,
    summarize_multisource_fusion,
)
from umkm_post_training.fusion.entropy import (
    compute_feature_entropy_profile,
    conditional_entropy,
    differential_binned_entropy,
    kl_divergence,
    mutual_information,
    shannon_entropy,
)
from umkm_post_training.fusion.noise import (
    evaluate_noise_entropy_curve,
    inject_categorical_dropout_noise,
    inject_gaussian_numeric_noise,
    inject_label_flip_noise,
)

__all__ = [
    "build_channel_fusion_priors",
    "compute_feature_entropy_profile",
    "conditional_entropy",
    "differential_binned_entropy",
    "evaluate_noise_entropy_curve",
    "fuse_umkm_sources",
    "inject_categorical_dropout_noise",
    "inject_gaussian_numeric_noise",
    "inject_label_flip_noise",
    "kl_divergence",
    "mutual_information",
    "shannon_entropy",
    "summarize_multisource_fusion",
]
