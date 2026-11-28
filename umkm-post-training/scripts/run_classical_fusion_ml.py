"""Run Classical Optimization, Graph Search, Multi-Source Fusion, Shannon Entropy, Noise & ML/DL."""

from __future__ import annotations

import argparse
import json
import sys

from umkm_post_training.classical.graph_search import run_all_graph_searches
from umkm_post_training.classical.optimization import (
    compute_sector_statistics,
    optimize_sector_allocation_pgd,
    optimize_sector_allocation_slsqp,
)
from umkm_post_training.config.loader import load_all_configs, resolve_paths, set_global_seed
from umkm_post_training.data.loaders import load_supporting_datasets, load_umkm_primary
from umkm_post_training.data.quality import run_quality_audit
from umkm_post_training.data.schema import coerce_umkm_numeric, normalize_placeholders
from umkm_post_training.datasets.splitting import entity_aware_split
from umkm_post_training.fusion.data_fusion import (
    build_channel_fusion_priors,
    fuse_umkm_sources,
    summarize_multisource_fusion,
)
from umkm_post_training.fusion.entropy import compute_feature_entropy_profile
from umkm_post_training.fusion.noise import evaluate_noise_entropy_curve
from umkm_post_training.ml.tabular_models import run_ml_dl_benchmark
from umkm_post_training.ml.visualizations import generate_all_research_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute classical, fusion, entropy, noise, and PyTorch/TF ML pipeline.")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)
    seed = configs.post_training.reproducibility.seed
    set_global_seed(seed)

    df_raw, _ = load_umkm_primary(paths.data_root)
    supporting = load_supporting_datasets(paths.data_root, include_large_synthetic=False)

    clean_df, placeholders = normalize_placeholders(df_raw)
    num_df = coerce_umkm_numeric(clean_df)
    num_df["healthy_profit"] = ((num_df["laba"] > 0) & (num_df["omset"] > 0)).astype(float)
    quality_report = run_quality_audit(num_df, entity_col="id_umkm", placeholder_counts=placeholders)

    # 1. Entity-aware split FIRST (strict featurization ordering)
    split = entity_aware_split(clean_df, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=seed)

    # 2. Multi-source fusion & channel priors
    fused_all = fuse_umkm_sources(clean_df, supporting, fit_priors_on_df=split.train_df)
    fusion_summary = summarize_multisource_fusion(clean_df, supporting, fused_all)
    channel_priors = build_channel_fusion_priors(supporting)

    # 3. Shannon Entropy & Controlled Noise Curve
    entropy_profile = compute_feature_entropy_profile(num_df, target_col="healthy_profit")
    noise_curve = evaluate_noise_entropy_curve(num_df, seed=seed)

    # 4. Classical Optimization & Graph Search
    sector_stats = compute_sector_statistics(split.train_df, max_sectors=8)
    opt_slsqp = optimize_sector_allocation_slsqp(sector_stats).to_dict()
    opt_pgd = optimize_sector_allocation_pgd(sector_stats).to_dict()
    graph_res = run_all_graph_searches(split.train_df, start="UMKM_Start", goal="outcome:High_Success")

    # 5. Classical ML + PyTorch MLP + TensorFlow MLP Benchmarks
    ml_report = run_ml_dl_benchmark(
        train_df=split.train_df,
        val_df=split.val_df,
        test_df=split.test_df,
        supporting_dfs=supporting,
        epochs=args.epochs,
        seed=seed,
    )

    exp_dir = paths.output_root / "ml_experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "fusion_summary": fusion_summary,
        "entropy_profile": entropy_profile,
        "noise_entropy_curve": noise_curve,
        "optimization": {"slsqp": opt_slsqp, "pgd": opt_pgd},
        "graph_search": {
            "node_count": graph_res["node_count"],
            "edge_count": graph_res["edge_count"],
            "searches": graph_res["searches"],
        },
        "ml_dl_benchmark": ml_report,
    }
    summary_path = exp_dir / "classical_fusion_ml_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    images_dir = paths.project_root / "assets" / "images"
    image_paths = generate_all_research_figures(
        images_dir=images_dir,
        entropy_profile=entropy_profile,
        noise_curve=noise_curve,
        opt_pgd=opt_pgd,
        opt_slsqp=opt_slsqp,
        graph_results=graph_res,
        quality_report=quality_report,
        fusion_summary=fusion_summary,
        channel_priors=channel_priors,
        ml_report=ml_report,
    )

    print(f"[ML/FUSION] Saved experiment JSON: {summary_path}")
    print(f"[ML/FUSION] Best model by F1: {ml_report['best_model_by_f1']} -> {ml_report['models'][ml_report['best_model_by_f1']]}")
    print(f"[ML/FUSION] Generated {len(image_paths)} figures under {images_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
