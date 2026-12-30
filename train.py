"""End-to-end training pipeline for CustomerGuard AI.

Executes:
1. Dataset loading & schema validation
2. Cleaning copy + comprehensive Phase 3 EDA summary JSON
3. EDA visualization generation (Matplotlib/Seaborn)
4. Leakage-free stratified train/test split (dropping CustomerID & Churn from X)
5. Hyperparameter tuning & training of Random Forest Classifier
6. Hyperparameter tuning & training of XGBoost Classifier (with scale_pos_weight)
7. Hold-out test evaluation & non-accuracy-only model selection
8. SHAP TreeExplainer global & local artifact generation
9. Model comparison charts & Markdown report generation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from config import (
    BEST_MODEL_META_PATH,
    CLEANED_DATASET_CSV,
    COMPARISON_REPORT_PATH,
    EDA_SUMMARY_PATH,
    ensure_directories,
)
from src.evaluation import compare_and_select_best, evaluate_model
from src.model_training import (
    compute_and_save_shap_artifacts,
    prepare_splits,
    train_random_forest,
    train_xgboost,
)
from src.preprocessing import (
    clean_dataset_for_eda,
    generate_eda_summary,
    load_raw_dataset,
    save_cleaned_dataset,
)
from src.visualization import generate_eda_figures, generate_model_figures


def run_training_pipeline(dataset_path: str | Path | None = None) -> dict:
    ensure_directories()

    print("[1/7] Loading and validating raw dataset...")
    df_raw = load_raw_dataset(dataset_path)
    print(f"      Loaded {len(df_raw):,} rows x {df_raw.shape[1]} columns.")

    print("[2/7] Generating cleaned dataset and Phase 3 EDA summary...")
    df_clean = clean_dataset_for_eda(df_raw)
    save_cleaned_dataset(df_clean)
    eda_summary = generate_eda_summary(df_raw, df_clean)
    ov = eda_summary["overview"]
    print(
        f"      Retained: {ov['retained_customers']:,} | Churned: {ov['churned_customers']:,} "
        f"({ov['churn_rate_pct']:.2f}%) | Missing cells (raw): {ov['total_missing_cells']:,}"
    )

    print("[3/7] Generating EDA visualizations...")
    eda_figs = generate_eda_figures(df_raw, df_clean)
    print(f"      Saved {len(eda_figs)} EDA figures.")

    print("[4/7] Creating stratified train/test split (leakage-free, deduplicated feature profiles)...")
    X_train, X_test, y_train, y_test, _, _ = prepare_splits(df_raw)
    print(f"      Unique profiles: {len(X_train) + len(X_test):,} | X_train: {X_train.shape} | X_test: {X_test.shape}")

    print("[5/7] Tuning & training Random Forest Classifier (5-fold Stratified CV)...")
    rf_train = train_random_forest(X_train, y_train, n_iter=24)
    print(
        f"      RF CV F1: {rf_train['cv_summary']['f1_mean']:.4f} | "
        f"CV ROC-AUC: {rf_train['cv_summary']['roc_auc_mean']:.4f} | "
        f"Fit: {rf_train['fit_time_sec']:.2f}s (Tune: {rf_train['tuning_time_sec']:.1f}s)"
    )

    print("[6/7] Tuning & training XGBoost Classifier (5-fold Stratified CV)...")
    xgb_train = train_xgboost(X_train, y_train, n_iter=30)
    print(
        f"      XGB CV F1: {xgb_train['cv_summary']['f1_mean']:.4f} | "
        f"CV ROC-AUC: {xgb_train['cv_summary']['roc_auc_mean']:.4f} | "
        f"Fit: {xgb_train['fit_time_sec']:.2f}s (Tune: {xgb_train['tuning_time_sec']:.1f}s)"
    )

    print("[7/7] Evaluating models on held-out test set & computing SHAP...")
    rf_eval = evaluate_model(rf_train, X_test, y_test)
    xgb_eval = evaluate_model(xgb_train, X_test, y_test)

    # Pick preliminary winner to build SHAP TreeExplainer on the winning pipeline
    prelim_best = max(
        [rf_eval, xgb_eval],
        key=lambda e: (e["metrics"]["f1_score"], e["metrics"]["roc_auc"], e["metrics"]["recall"]),
    )
    best_pipe = rf_train["pipeline"] if prelim_best["model_name"] == "Random Forest" else xgb_train["pipeline"]

    shap_artifacts = None
    try:
        shap_artifacts = compute_and_save_shap_artifacts(
            best_model_name=prelim_best["model_name"],
            pipeline=best_pipe,
            X_test=X_test,
            max_samples=400,
        )
        print(f"      Computed SHAP values on {shap_artifacts['sample_size']} test samples.")
    except Exception as exc:
        print(f"      [WARN] SHAP computation skipped: {exc}")

    comparison = compare_and_select_best(
        rf_eval,
        xgb_eval,
        shap_importance=shap_artifacts["shap_importance"] if shap_artifacts else None,
    )
    model_figs = generate_model_figures(comparison, shap_artifacts)

    print("\n=== TRAINING COMPLETE ===")
    print(f"Best Model: {comparison['best_model']}")
    for name in ("Random Forest", "XGBoost"):
        m = comparison["models"][name]["metrics"]
        print(
            f"  {name:14s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} | AUC={m['roc_auc']:.4f} | "
            f"Fit={m['training_time_sec']:.2f}s"
        )
    print(f"\nArtifacts saved:")
    print(f"  - Cleaned data : {CLEANED_DATASET_CSV}")
    print(f"  - EDA summary  : {EDA_SUMMARY_PATH}")
    print(f"  - Best metadata: {BEST_MODEL_META_PATH}")
    print(f"  - Report       : {COMPARISON_REPORT_PATH}")
    print(f"  - Figures      : {len(eda_figs) + len(model_figs)} PNGs in reports/figures/")
    return comparison


if __name__ == "__main__":
    arg_path = sys.argv[1] if len(sys.argv) > 1 else None
    run_training_pipeline(arg_path)
