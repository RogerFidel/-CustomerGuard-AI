"""Model evaluation, ROC/PR curves, comparison reporting, and feature importances."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from config import (
    BEST_MODEL_META_PATH,
    COMPARISON_REPORT_PATH,
    FEATURE_IMPORTANCES_CSV,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_JSON,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    ensure_directories,
)
from src.feature_engineering import get_feature_display_name
from src.preprocessing import extract_feature_names


def evaluate_model(
    train_result: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out stratified test set."""
    pipeline: Pipeline = train_result["pipeline"]
    model_name: str = train_result["model_name"]

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fpr, tpr, roc_thr = roc_curve(y_test, y_prob)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)

    cls_report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Retained (0)", "Churned (1)"],
        output_dict=True,
        zero_division=0,
    )
    cls_report_text = classification_report(
        y_test,
        y_pred,
        target_names=["Retained (0)", "Churned (1)"],
        zero_division=0,
    )

    # Feature importances from fitted model
    raw_names = extract_feature_names(pipeline)
    estimator = pipeline.named_steps["classifier"]
    importances = estimator.feature_importances_
    fi_df = (
        pd.DataFrame(
            {
                "raw_feature": raw_names,
                "feature": [get_feature_display_name(n) for n in raw_names],
                "importance": [float(v) for v in importances],
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model_name": model_name,
        "threshold": threshold,
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "training_time_sec": train_result["fit_time_sec"],
            "tuning_time_sec": train_result["tuning_time_sec"],
        },
        "cv_summary": {k: round(v, 4) for k, v in train_result["cv_summary"].items()},
        "best_params": train_result["best_params"],
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report": cls_report_dict,
        "classification_report_text": cls_report_text,
        "roc_curve": {
            "fpr": [round(float(x), 5) for x in fpr],
            "tpr": [round(float(x), 5) for x in tpr],
        },
        "pr_curve": {
            "precision": [round(float(x), 5) for x in pr_prec[:: max(1, len(pr_prec) // 200)]],
            "recall": [round(float(x), 5) for x in pr_rec[:: max(1, len(pr_rec) // 200)]],
        },
        "feature_importances": fi_df.to_dict(orient="records"),
        "model_path": train_result["model_path"],
    }


def compare_and_select_best(
    rf_eval: dict[str, Any],
    xgb_eval: dict[str, Any],
    shap_importance: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare Random Forest and XGBoost and pick the winner using F1 then ROC-AUC."""
    candidates = [rf_eval, xgb_eval]
    # Primary metric: F1-score (balances precision & recall on minority churn class)
    # Tie-breakers: ROC-AUC, then Recall
    winner = max(
        candidates,
        key=lambda e: (
            e["metrics"]["f1_score"],
            e["metrics"]["roc_auc"],
            e["metrics"]["recall"],
        ),
    )
    loser = xgb_eval if winner["model_name"] == "Random Forest" else rf_eval

    selection_reason = (
        f"{winner['model_name']} was selected over {loser['model_name']} based on "
        f"minority-class F1-score ({winner['metrics']['f1_score']:.4f} vs "
        f"{loser['metrics']['f1_score']:.4f}), ROC-AUC ({winner['metrics']['roc_auc']:.4f} vs "
        f"{loser['metrics']['roc_auc']:.4f}), and Recall ({winner['metrics']['recall']:.4f} vs "
        f"{loser['metrics']['recall']:.4f}) — avoiding accuracy-only bias on an imbalanced dataset."
    )

    ensure_directories()

    # Save comparison CSV
    rows = []
    for e in candidates:
        m = e["metrics"]
        rows.append(
            {
                "Model": e["model_name"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "CV F1 Mean": e["cv_summary"]["f1_mean"],
                "CV ROC-AUC Mean": e["cv_summary"]["roc_auc_mean"],
                "Fit Time (s)": m["training_time_sec"],
                "Tuning Time (s)": m["tuning_time_sec"],
                "Selected Best": e["model_name"] == winner["model_name"],
            }
        )
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(MODEL_COMPARISON_CSV, index=False)

    # Combine feature importances
    rf_fi = pd.DataFrame(rf_eval["feature_importances"])[["raw_feature", "feature", "importance"]].rename(
        columns={"importance": "rf_importance"}
    )
    xgb_fi = pd.DataFrame(xgb_eval["feature_importances"])[["raw_feature", "importance"]].rename(
        columns={"importance": "xgb_importance"}
    )
    merged_fi = rf_fi.merge(xgb_fi, on="raw_feature", how="outer").fillna(0.0)
    if shap_importance:
        shap_df = pd.DataFrame(shap_importance)[["raw_feature", "mean_abs_shap"]]
        merged_fi = merged_fi.merge(shap_df, on="raw_feature", how="left").fillna(0.0)
    else:
        merged_fi["mean_abs_shap"] = 0.0

    best_col = "rf_importance" if winner["model_name"] == "Random Forest" else "xgb_importance"
    merged_fi = merged_fi.sort_values(
        "mean_abs_shap" if shap_importance else best_col, ascending=False
    ).reset_index(drop=True)
    merged_fi.to_csv(FEATURE_IMPORTANCES_CSV, index=False)

    comparison_payload = {
        "best_model": winner["model_name"],
        "selection_reason": selection_reason,
        "models": {
            "Random Forest": rf_eval,
            "XGBoost": xgb_eval,
        },
    }
    with open(MODEL_COMPARISON_JSON, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)

    best_meta = {
        "best_model": winner["model_name"],
        "model_path": winner["model_path"],
        "metrics": winner["metrics"],
        "cv_summary": winner["cv_summary"],
        "best_params": winner["best_params"],
        "selection_reason": selection_reason,
        "risk_thresholds": {
            "low_max": RISK_LOW_THRESHOLD,
            "high_min": RISK_HIGH_THRESHOLD,
        },
    }
    with open(BEST_MODEL_META_PATH, "w", encoding="utf-8") as f:
        json.dump(best_meta, f, indent=2)

    write_markdown_report(comparison_payload, comp_df, merged_fi.head(12))
    return comparison_payload


def write_markdown_report(
    comparison: dict[str, Any],
    comp_df: pd.DataFrame,
    top_features: pd.DataFrame,
) -> None:
    """Write a clean Markdown model comparison report with actual measured results."""
    lines = [
        "# CustomerGuard AI — Model Comparison Report",
        "",
        f"**Selected Best Model:** `{comparison['best_model']}`",
        "",
        f"> {comparison['selection_reason']}",
        "",
        "## Test Set Performance Comparison",
        "",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | CV F1 | Fit Time (s) | Tuning Time (s) | Best |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for _, r in comp_df.iterrows():
        badge = "Yes" if r["Selected Best"] else "No"
        lines.append(
            f"| {r['Model']} | {r['Accuracy']:.4f} | {r['Precision']:.4f} | {r['Recall']:.4f} | "
            f"{r['F1-Score']:.4f} | {r['ROC-AUC']:.4f} | {r['PR-AUC']:.4f} | {r['CV F1 Mean']:.4f} | "
            f"{r['Fit Time (s)']:.3f} | {r['Tuning Time (s)']:.2f} | {badge} |"
        )

    for model_name in ("Random Forest", "XGBoost"):
        info = comparison["models"][model_name]
        cm = info["confusion_matrix"]
        lines.extend(
            [
                "",
                f"## {model_name}",
                "",
                f"- **Best Hyperparameters:** `{info['best_params']}`",
                f"- **Confusion Matrix (Test Set):** TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}",
                "",
                "```text",
                info["classification_report_text"].strip(),
                "```",
            ]
        )

    lines.extend(
        [
            "",
            "## Top Predictive Features (SHAP / Tree Importance)",
            "",
            "| Rank | Feature | RF Importance | XGB Importance | Mean |SHAP| |",
            "| ---: | :--- | ---: | ---: | ---: |",
        ]
    )
    for idx, row in top_features.iterrows():
        lines.append(
            f"| {idx + 1} | {row['feature']} | {row['rf_importance']:.4f} | "
            f"{row['xgb_importance']:.4f} | {row['mean_abs_shap']:.4f} |"
        )

    lines.extend(
        [
            "",
            "> **Note on Interpretability:** Feature importance and SHAP values explain "
            "how the trained models rely on statistical associations in the data to compute "
            "predicted churn risk; they do **not** prove causal relationships.",
            "",
        ]
    )

    ensure_directories()
    COMPARISON_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
