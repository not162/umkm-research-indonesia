"""Publication-grade PNG visualization generators for README and research notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def plot_shannon_entropy_and_noise(
    entropy_profile: list[dict[str, Any]],
    noise_curve: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot feature Shannon entropy / mutual information and noise-induced entropy drift."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Shannon entropy & mutual information
    features = [item["feature"] for item in entropy_profile]
    entropies = [item["shannon_entropy_bits"] for item in entropy_profile]
    mis = [item["mutual_information_bits"] for item in entropy_profile]

    y_pos = np.arange(len(features))
    axes[0].barh(y_pos - 0.18, entropies, height=0.35, color="#1f77b4", label="Shannon Entropy H(X) [bits]")
    axes[0].barh(y_pos + 0.18, mis, height=0.35, color="#ff7f0e", label="Mutual Info I(X; Y) [bits]")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(features)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Bits")
    axes[0].set_title("Shannon Entropy & Mutual Information by UMKM Feature")
    axes[0].legend(loc="lower right", fontsize=8)

    # Right: Noise level vs KL divergence & Entropy
    levels = [row["noise_level"] * 100.0 for row in noise_curve]
    omset_ent = [row["omset_entropy_bits"] for row in noise_curve]
    kl_vals = [row["omset_kl_divergence"] for row in noise_curve]

    ax2 = axes[1].twinx()
    l1 = axes[1].plot(levels, omset_ent, marker="o", color="#2ca02c", linewidth=2, label="Omset Binned Entropy (bits)")
    l2 = ax2.plot(levels, kl_vals, marker="s", linestyle="--", color="#d62728", linewidth=2, label="KL Divergence D_KL(P||Q)")
    axes[1].set_xlabel("Injected Gaussian/Dropout Noise (%)")
    axes[1].set_ylabel("Shannon Entropy (bits)", color="#2ca02c")
    ax2.set_ylabel("KL Divergence (bits)", color="#d62728")
    axes[1].set_title("Entropy Drift & Distribution Divergence under Noise")
    lines = l1 + l2
    axes[1].legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_classical_optimization_and_graph(
    opt_pgd: dict[str, Any],
    opt_slsqp: dict[str, Any],
    graph_results: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot classical optimization convergence + sector weights and graph search comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: PGD convergence curve + optimal weights inset text
    hist = opt_pgd.get("history", [])
    axes[0].plot(range(1, len(hist) + 1), hist, color="#4c72b0", linewidth=2, label="PGD Objective -(ROI - lambda*Risk^2)")
    axes[0].axhline(
        opt_slsqp.get("objective_value", 0.0),
        color="#dd8452",
        linestyle="--",
        linewidth=1.8,
        label=f"SLSQP Optimum ({opt_slsqp.get('objective_value'):.4f})",
    )
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Objective Value")
    axes[0].set_title("Classical Constrained Sector Allocation Convergence")
    axes[0].legend(fontsize=8)

    # Right: Graph Search Comparison (Cost & Expanded Nodes)
    searches = graph_results.get("searches", [])
    algos = [s["algorithm"] for s in searches]
    costs = [s["total_cost"] if s["found"] else 0.0 for s in searches]
    expanded = [s["nodes_expanded"] for s in searches]

    x = np.arange(len(algos))
    width = 0.36
    b1 = axes[1].bar(x - width / 2, costs, width=width, color="#55a868", label="Path Cost (Financial Friction)")
    ax_right = axes[1].twinx()
    b2 = ax_right.bar(x + width / 2, expanded, width=width, color="#8172b3", alpha=0.85, label="Nodes Expanded")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(algos)
    axes[1].set_ylim(0, max(costs or [1.0]) * 1.25)
    ax_right.set_ylim(0, max(expanded or [1]) * 1.25)
    axes[1].set_ylabel("Total Path Cost", color="#55a868")
    ax_right.set_ylabel("Nodes Expanded", color="#8172b3")
    axes[1].set_title(f"UMKM Ecosystem Graph Search ({graph_results.get('node_count')} Nodes)")
    axes[1].legend([b1[0], b2[0]], ["Path Cost", "Nodes Expanded"], loc="upper right", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_fusion_and_anomalies(
    quality_report: dict[str, Any],
    fusion_summary: dict[str, Any],
    channel_priors: Any,
    output_path: Path,
) -> Path:
    """Plot accounting anomaly breakdown and multi-source fusion coverage."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Accounting anomaly counts
    anom = quality_report.get("accounting_anomalies", {}).get("anomaly_counts", {})
    labels = [
        "Cost > Omset\n(Laba > 0)",
        "Negative Laba",
        "Zero/Neg Omset\n(All)",
        "Laba > Omset",
    ]
    values = [
        anom.get("biaya_karyawan_exceeds_omset_with_positive_laba", 0),
        anom.get("negative_laba", 0),
        anom.get("zero_or_negative_omset", 0),
        anom.get("laba_exceeds_omset", 0),
    ]
    colors = ["#c44e52", "#dd8452", "#ccb974", "#8172b3"]
    bars = axes[0].bar(labels, values, color=colors)
    axes[0].set_ylim(0, max(values or [1]) * 1.15)
    axes[0].set_ylabel("Row Count (out of 13,564)")
    axes[0].set_title("Phase 2 Audited Accounting Anomalies & Losses")
    for bar, val in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 180, f"{val:,}", ha="center", va="bottom", fontsize=8)

    # Right: Multi-source record fusion contribution
    src_counts = fusion_summary.get("source_row_counts", {})
    src_names = list(src_counts.keys())
    src_vals = list(src_counts.values())
    bars2 = axes[1].barh(src_names, src_vals, color="#4c72b0")
    axes[1].set_xlim(0, max(src_vals or [1]) * 1.18)
    axes[1].set_xlabel("Record Count")
    axes[1].set_title(f"Multi-Source UMKM Fusion ({fusion_summary.get('fused_feature_count')} Fused Features)")
    for bar, val in zip(bars2, src_vals):
        axes[1].text(val + 180, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_ml_dl_comparison(ml_report: dict[str, Any], output_path: Path) -> Path:
    """Plot Classical ML vs PyTorch & TensorFlow benchmark scores and training loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    models = ml_report.get("models", {})
    names = list(models.keys())
    accs = [models[m]["accuracy"] for m in names]
    f1s = [models[m]["f1"] for m in names]
    aucs = [models[m]["roc_auc"] for m in names]

    x = np.arange(len(names))
    w = 0.25
    axes[0].bar(x - w, accs, width=w, label="Accuracy", color="#4c72b0")
    axes[0].bar(x, f1s, width=w, label="F1-Score", color="#55a868")
    axes[0].bar(x + w, aucs, width=w, label="ROC-AUC", color="#dd8452")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0.0, 1.18)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Classical ML vs PyTorch & TensorFlow (Held-Out Test Split)")
    axes[0].legend(loc="upper center", ncol=3, fontsize=8)

    # Right: PyTorch & TensorFlow Loss Curves
    histories = ml_report.get("dl_training_histories", {})
    pt_h = histories.get("PyTorch_MLP", {})
    tf_h = histories.get("TensorFlow_MLP", {})
    epochs_pt = range(1, len(pt_h.get("train_loss", [])) + 1)
    epochs_tf = range(1, len(tf_h.get("train_loss", [])) + 1)

    if epochs_pt:
        axes[1].plot(epochs_pt, pt_h["train_loss"], label="PyTorch Train Loss", color="#1f77b4", linewidth=2)
        axes[1].plot(epochs_pt, pt_h["val_loss"], linestyle="--", label="PyTorch Val Loss", color="#1f77b4", linewidth=1.6)
    if epochs_tf:
        axes[1].plot(epochs_tf, tf_h["train_loss"], label="TensorFlow Train Loss", color="#d62728", linewidth=2)
        axes[1].plot(epochs_tf, tf_h["val_loss"], linestyle="--", label="TensorFlow Val Loss", color="#d62728", linewidth=1.6)
    elif "TensorFlow_MLP" in ml_report.get("blocked_models", {}):
        axes[1].text(
            0.5,
            0.92,
            "TensorFlow_MLP: BLOCKED locally (tf/tf-nightly conflict; runs on Colab)",
            transform=axes[1].transAxes,
            ha="center",
            fontsize=8,
            color="#a94442",
        )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary Cross-Entropy Loss")
    axes[1].set_title("PyTorch vs TensorFlow Convergence Curves")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_noise_robustness_and_confusion(ml_report: dict[str, Any], output_path: Path) -> Path:
    """Plot F1 degradation under feature noise and confusion matrix of the best model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    rob = ml_report.get("noise_robustness", {})
    for model_name, curve in rob.items():
        levels = [pt["noise_level"] * 100.0 for pt in curve]
        f1_vals = [pt["f1"] for pt in curve]
        axes[0].plot(levels, f1_vals, marker="o", linewidth=2, label=model_name)
    axes[0].set_xlabel("Injected Test Feature Noise (%)")
    axes[0].set_ylabel("Test F1-Score")
    axes[0].set_ylim(0.92, 1.008)
    axes[0].set_title("Model Robustness Under Progressive Gaussian + Dropout Noise")
    axes[0].legend(fontsize=8)

    best_name = ml_report.get("best_model_by_f1", "RandomForest")
    cm = np.asarray(ml_report["models"][best_name]["confusion_matrix"], dtype=int)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=axes[1],
        xticklabels=["Needs Impr (0)", "Healthy Profit (1)"],
        yticklabels=["Needs Impr (0)", "Healthy Profit (1)"],
    )
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    axes[1].set_title(f"Confusion Matrix: {best_name} (Held-Out Test)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_research_figures(
    images_dir: Path,
    entropy_profile: list[dict[str, Any]],
    noise_curve: list[dict[str, Any]],
    opt_pgd: dict[str, Any],
    opt_slsqp: dict[str, Any],
    graph_results: dict[str, Any],
    quality_report: dict[str, Any],
    fusion_summary: dict[str, Any],
    channel_priors: Any,
    ml_report: dict[str, Any],
) -> dict[str, str]:
    """Generate and save all 5 PNG visualizations into images_dir."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "shannon_entropy_noise": str(
            plot_shannon_entropy_and_noise(
                entropy_profile, noise_curve, images_dir / "01_shannon_entropy_and_noise.png"
            )
        ),
        "classical_opt_graph": str(
            plot_classical_optimization_and_graph(
                opt_pgd, opt_slsqp, graph_results, images_dir / "02_classical_optimization_and_graph.png"
            )
        ),
        "fusion_anomalies": str(
            plot_fusion_and_anomalies(
                quality_report, fusion_summary, channel_priors, images_dir / "03_data_fusion_and_anomalies.png"
            )
        ),
        "ml_dl_comparison": str(
            plot_ml_dl_comparison(ml_report, images_dir / "04_ml_dl_model_comparison.png")
        ),
        "noise_robustness_confusion": str(
            plot_noise_robustness_and_confusion(ml_report, images_dir / "05_noise_robustness_and_confusion.png")
        ),
    }
    return paths
