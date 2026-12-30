"""Publication-grade dark-navy Matplotlib & Seaborn visualizations for CustomerGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    FIGURES_DIR,
    NUMERIC_RAW_COLS,
    TARGET_COLUMN,
    THEME,
    ensure_directories,
)


def apply_dark_style() -> None:
    """Apply consistent dark-navy + purple + electric-blue aesthetic to Matplotlib."""
    plt.rcParams.update(
        {
            "figure.facecolor": THEME["bg_navy"],
            "axes.facecolor": THEME["surface"],
            "axes.edgecolor": THEME["border"],
            "axes.labelcolor": THEME["text_primary"],
            "axes.titlecolor": THEME["text_primary"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.color": THEME["text_secondary"],
            "ytick.color": THEME["text_secondary"],
            "text.color": THEME["text_primary"],
            "grid.color": THEME["border"],
            "grid.alpha": 0.5,
            "legend.facecolor": THEME["surface_alt"],
            "legend.edgecolor": THEME["border"],
            "legend.labelcolor": THEME["text_primary"],
            "savefig.facecolor": THEME["bg_navy"],
            "savefig.edgecolor": THEME["bg_navy"],
            "savefig.dpi": 160,
            "font.family": "DejaVu Sans",
        }
    )


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    ensure_directories()
    out = FIGURES_DIR / filename
    fig.savefig(out, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out


def generate_eda_figures(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> list[Path]:
    """Generate comprehensive Phase 3 EDA visualizations."""
    apply_dark_style()
    saved: list[Path] = []

    # 1. Churn Distribution & Missing Values
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    colors = [THEME["accent_blue"], THEME["accent_purple"]]
    bars = axes[0].bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors, width=0.55, edgecolor=THEME["border"])
    axes[0].set_title("Customer Churn Distribution")
    axes[0].set_ylabel("Customer Count")
    axes[0].grid(axis="y", linestyle="--")
    total = len(df_clean)
    for bar, val in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        pct = 100.0 * val / total
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.015,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    miss = df_raw.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    axes[1].barh(miss.index, 100.0 * miss.values / len(df_raw), color=THEME["accent_cyan"], edgecolor=THEME["border"])
    axes[1].set_title("Missing Values by Feature (Raw Dataset)")
    axes[1].set_xlabel("Missing Percentage (%)")
    axes[1].grid(axis="x", linestyle="--")
    for idx, (col, cnt) in enumerate(miss.items()):
        pct = 100.0 * cnt / len(df_raw)
        axes[1].text(pct + 0.12, idx, f"{cnt} ({pct:.1f}%)", va="center", fontsize=9)
    axes[1].set_xlim(0, max(100.0 * miss.values / len(df_raw)) * 1.32)

    fig.suptitle("Dataset Overview & Data Quality Audit", fontsize=15, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, "01_churn_and_missing.png"))

    # 2. Correlation Heatmap
    corr_cols = NUMERIC_RAW_COLS + ["EngagementScore", "CouponUsageRate", TARGET_COLUMN]
    corr = df_clean[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    cmap = sns.diverging_palette(260, 200, s=90, l=55, center="dark", as_cmap=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        vmin=-0.6,
        vmax=0.6,
        linewidths=0.6,
        linecolor=THEME["bg_navy"],
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Numeric & Engineered Features)", pad=14)
    saved.append(_save_fig(fig, "02_correlation_heatmap.png"))

    # 3. Engagement & Behavioral Analysis
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    sns.kdeplot(
        data=df_clean,
        x="Tenure",
        hue=TARGET_COLUMN,
        common_norm=False,
        fill=True,
        alpha=0.35,
        palette={0: THEME["accent_blue"], 1: THEME["accent_purple"]},
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Tenure Distribution by Churn Status")
    axes[0, 0].set_xlabel("Tenure (Months)")
    axes[0, 0].legend(title="Churn", labels=["Churned (1)", "Retained (0)"])

    complain_rate = df_clean.groupby("Complain")[TARGET_COLUMN].mean() * 100
    c_bars = axes[0, 1].bar(["No Complaint (0)", "Complaint (1)"], complain_rate.values, color=[THEME["accent_blue"], THEME["accent_purple"]], width=0.5)
    axes[0, 1].set_title("Churn Rate by Complaint Status")
    axes[0, 1].set_ylabel("Churn Rate (%)")
    axes[0, 1].set_ylim(0, max(complain_rate.values) * 1.25)
    axes[0, 1].grid(axis="y", linestyle="--")
    for b, v in zip(c_bars, complain_rate.values):
        axes[0, 1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")

    sat_rate = df_clean.groupby("SatisfactionScore")[TARGET_COLUMN].mean() * 100
    axes[1, 0].plot(sat_rate.index, sat_rate.values, marker="o", markersize=9, linewidth=2.8, color=THEME["accent_cyan"])
    axes[1, 0].fill_between(sat_rate.index, sat_rate.values, color=THEME["accent_cyan"], alpha=0.15)
    axes[1, 0].set_title("Churn Rate by Satisfaction Score")
    axes[1, 0].set_xlabel("Satisfaction Score (1–5)")
    axes[1, 0].set_ylabel("Churn Rate (%)")
    axes[1, 0].set_xticks([1, 2, 3, 4, 5])
    axes[1, 0].grid(True, linestyle="--")

    cat_rate = df_clean.groupby("PreferedOrderCat")[TARGET_COLUMN].mean().sort_values() * 100
    axes[1, 1].barh(cat_rate.index, cat_rate.values, color=THEME["accent_purple"], edgecolor=THEME["border"])
    axes[1, 1].set_title("Churn Rate by Preferred Order Category")
    axes[1, 1].set_xlabel("Churn Rate (%)")
    axes[1, 1].set_xlim(0, max(cat_rate.values) * 1.25)
    axes[1, 1].grid(axis="x", linestyle="--")
    for idx, v in enumerate(cat_rate.values):
        axes[1, 1].text(v + 0.4, idx, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")

    fig.suptitle("Customer Engagement & Churn Drivers", fontsize=15, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, "03_engagement_analysis.png"))

    # 4. Outlier Investigation Boxplots
    outlier_cols = ["Tenure", "WarehouseToHome", "DaySinceLastOrder", "OrderCount", "NumberOfAddress", "CashbackAmount"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, col in zip(axes.ravel(), outlier_cols):
        sns.boxplot(
            data=df_clean,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            palette={0: THEME["accent_blue"], 1: THEME["accent_purple"]},
            legend=False,
            flierprops={"marker": "o", "markersize": 3, "alpha": 0.45, "markerfacecolor": THEME["accent_cyan"]},
            ax=ax,
        )
        ax.set_title(col)
        ax.set_xlabel("Churn (0=Retained, 1=Churned)")
        ax.grid(axis="y", linestyle="--")
    fig.suptitle("Outlier Investigation Across Key Numeric Features", fontsize=15, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, "04_outlier_investigation.png"))

    return saved


def generate_model_figures(
    comparison: dict[str, Any],
    shap_artifacts: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate model comparison, ROC curves, confusion matrices, and SHAP summary figures."""
    apply_dark_style()
    saved: list[Path] = []

    rf = comparison["models"]["Random Forest"]
    xgb = comparison["models"]["XGBoost"]

    # 5. ROC Curves & Metric Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    axes[0].plot(
        rf["roc_curve"]["fpr"],
        rf["roc_curve"]["tpr"],
        color=THEME["accent_blue"],
        linewidth=2.6,
        label=f"Random Forest (AUC = {rf['metrics']['roc_auc']:.4f})",
    )
    axes[0].plot(
        xgb["roc_curve"]["fpr"],
        xgb["roc_curve"]["tpr"],
        color=THEME["accent_purple"],
        linewidth=2.6,
        label=f"XGBoost (AUC = {xgb['metrics']['roc_auc']:.4f})",
    )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color=THEME["text_secondary"], linewidth=1.4, label="Random Baseline")
    axes[0].set_title("ROC Curve Comparison (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--")

    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metric_names))
    w = 0.36
    rf_vals = [rf["metrics"][m] for m in metric_names]
    xgb_vals = [xgb["metrics"][m] for m in metric_names]

    b1 = axes[1].bar(x - w / 2, rf_vals, width=w, color=THEME["accent_blue"], label="Random Forest")
    b2 = axes[1].bar(x + w / 2, xgb_vals, width=w, color=THEME["accent_purple"], label="XGBoost")
    axes[1].set_title("Evaluation Metrics Comparison")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metric_labels)
    axes[1].set_ylim(0.7, 1.04)
    axes[1].set_ylabel("Score")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="y", linestyle="--")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", fontsize=8)

    fig.suptitle("Random Forest vs XGBoost — Performance Overview", fontsize=15, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, "05_roc_and_metrics_comparison.png"))

    # 6. Confusion Matrices side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, model_info, color_end in (
        (axes[0], rf, THEME["accent_blue"]),
        (axes[1], xgb, THEME["accent_purple"]),
    ):
        cm = np.array(model_info["confusion_matrix"]["matrix"])
        cmap = sns.light_palette(color_end, as_cmap=True)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=["Pred: Retained", "Pred: Churned"],
            yticklabels=["Actual: Retained", "Actual: Churned"],
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(f"{model_info['model_name']} Confusion Matrix")
    fig.suptitle("Test Set Confusion Matrices", fontsize=15, fontweight="bold", y=1.03)
    saved.append(_save_fig(fig, "06_confusion_matrices.png"))

    # 7. Feature Importance Comparison (SHAP or Tree)
    if shap_artifacts and shap_artifacts.get("shap_importance"):
        top_df = pd.DataFrame(shap_artifacts["shap_importance"]).head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10.5, 6.8))
        colors = plt.cm.cool(np.linspace(0.25, 0.85, len(top_df)))
        ax.barh(top_df["feature"], top_df["mean_abs_shap"], color=colors, edgecolor=THEME["border"])
        ax.set_title(f"Top 15 Churn Drivers — Mean |SHAP| Value ({shap_artifacts['model_name']})")
        ax.set_xlabel("Mean Absolute SHAP Value (Impact on Log-Odds / Probability)")
        ax.grid(axis="x", linestyle="--")
        saved.append(_save_fig(fig, "07_shap_feature_importance.png"))

    return saved
