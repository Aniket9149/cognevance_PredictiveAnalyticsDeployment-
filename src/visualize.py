"""
High-Resolution Visualization Module
------------------------------------
Exports 6 publication-quality PNG charts to `outputs/charts/`:
  1. 01_target_distribution.png        — Churn class balance overview
  2. 02_feature_correlation_heatmap.png — Numeric + engineered feature correlations
  3. 03_model_comparison.png           — Accuracy, F1-Score & ROC-AUC across 4 models
  4. 04_roc_curves_comparison.png      — ROC curves overlay for all 4 models
  5. 05_confusion_matrix.png           — Holdout confusion matrix of best model
  6. 06_top_feature_importances.png    — Top 12 drivers of customer churn
"""

from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"

NAVY = "#0F172A"
TEAL = "#0F766E"
AMBER = "#D97706"
BLUE = "#2563EB"
RED = "#DC2626"


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def plot_target_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    counts = df["Churn"].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(labels, counts.values, color=[TEAL, RED], width=0.52, edgecolor="white")
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + total * 0.015,
            f"{int(h):,}  ({h/total*100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_title("Customer Churn Target Distribution", pad=14)
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, counts.max() * 1.16)
    fig.tight_layout()
    path = out_dir / "01_target_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    num_df = df.select_dtypes(include="number")
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Raw + Engineered Numeric Features)", pad=12)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    path = out_dir / "02_feature_correlation_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_model_comparison(comp_df: pd.DataFrame, out_dir: Path) -> Path:
    models = comp_df["model"].tolist()
    x = np.arange(len(models))
    w = 0.24

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    b1 = ax.bar(x - w, comp_df["accuracy"] * 100, w, label="Accuracy", color=BLUE)
    b2 = ax.bar(x, comp_df["f1_score"] * 100, w, label="F1-Score", color=AMBER)
    b3 = ax.bar(x + w, comp_df["roc_auc"] * 100, w, label="ROC-AUC", color=TEAL)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=NAVY,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Multi-Model Benchmark Comparison (Holdout Test Set)", pad=14)
    ax.legend(frameon=True, facecolor="white", loc="lower right")
    fig.tight_layout()
    path = out_dir / "03_model_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_roc_curves(roc_data: dict, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    palette = [BLUE, TEAL, AMBER, "#7C3AED"]
    for (name, info), color in zip(roc_data.items(), palette):
        ax.plot(
            info["fpr"],
            info["tpr"],
            color=color,
            linewidth=2.2,
            label=f"{name} (AUC = {info['auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.4, label="Random Baseline")
    ax.set_title("ROC Curves Comparison Across Models", pad=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    path = out_dir / "04_roc_curves_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confusion_matrix(cm: np.ndarray, best_name: str, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        linewidths=1.0,
        linecolor="white",
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_name}", pad=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    path = out_dir / "05_confusion_matrix.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_top_features(feat_df: pd.DataFrame, best_name: str, out_dir: Path) -> Path:
    top = feat_df.head(12).sort_values("importance", ascending=True)
    short_names = [f if len(f) <= 34 else f[:31] + "..." for f in top["feature"]]

    fig, ax = plt.subplots(figsize=(9.5, 6))
    bars = ax.barh(short_names, top["importance"], color=sns.color_palette("mako", len(top)))
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + top["importance"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f}",
            va="center",
            fontsize=8.5,
            color=NAVY,
        )
    ax.set_title(f"Top 12 Churn Feature Importances ({best_name})", pad=12)
    ax.set_xlabel("Importance Magnitude")
    ax.set_xlim(0, top["importance"].max() * 1.18)
    fig.tight_layout()
    path = out_dir / "06_top_feature_importances.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_all_charts() -> list[Path]:
    configure_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    full_df = pd.concat([train_df, test_df], ignore_index=True)

    comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    artifacts = joblib.load(OUTPUTS_DIR / "eval_artifacts.joblib")

    saved = [
        plot_target_distribution(full_df, CHARTS_DIR),
        plot_correlation_heatmap(full_df, CHARTS_DIR),
        plot_model_comparison(comp_df, CHARTS_DIR),
        plot_roc_curves(artifacts["roc_data"], CHARTS_DIR),
        plot_confusion_matrix(artifacts["confusion_matrix"], artifacts["best_model"], CHARTS_DIR),
        plot_top_features(artifacts["top_features"], artifacts["best_model"], CHARTS_DIR),
    ]
    print(f"Generated {len(saved)} high-resolution charts in outputs/charts:")
    for p in saved:
        print(f"  - {p.name}")
    return saved


if __name__ == "__main__":
    generate_all_charts()
