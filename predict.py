"""Inference and local SHAP explanation module for CustomerGuard AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import (
    BEST_MODEL_META_PATH,
    REQUIRED_FEATURE_COLS,
    RF_MODEL_PATH,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    XGB_MODEL_PATH,
)
from src.feature_engineering import get_feature_display_name
from src.preprocessing import extract_feature_names


def load_model_pipeline(model_choice: str = "Best"):
    """Load a trained scikit-learn Pipeline by name ('Best', 'Random Forest', or 'XGBoost')."""
    if model_choice == "Best":
        if BEST_MODEL_META_PATH.exists():
            meta = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))
            resolved_name = meta.get("best_model", "XGBoost")
        else:
            resolved_name = "XGBoost" if XGB_MODEL_PATH.exists() else "Random Forest"
    else:
        resolved_name = model_choice

    path = RF_MODEL_PATH if resolved_name == "Random Forest" else XGB_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found: {path}. Run `python train.py` first."
        )
    return joblib.load(path), resolved_name


def classify_risk(probability: float) -> str:
    """Map churn probability to a business risk tier."""
    if probability < RISK_LOW_THRESHOLD:
        return "Low Risk"
    if probability < RISK_HIGH_THRESHOLD:
        return "Medium Risk"
    return "High Risk"


def explain_single_prediction(pipeline, input_df: pd.DataFrame, top_k: int = 8) -> list[dict[str, Any]]:
    """Compute local SHAP feature contributions for a single customer row."""
    import shap

    X_transformed = pipeline.named_steps["preprocessor"].transform(input_df)
    estimator = pipeline.named_steps["classifier"]
    raw_names = extract_feature_names(pipeline)

    explainer = shap.TreeExplainer(estimator)
    sv = explainer.shap_values(X_transformed)

    if isinstance(sv, list):
        row_sv = np.asarray(sv[1])[0]
    elif np.asarray(sv).ndim == 3:
        row_sv = np.asarray(sv)[0, :, 1]
    else:
        row_sv = np.asarray(sv)[0]

    contributions = []
    for raw_name, shap_val, feat_val in zip(raw_names, row_sv, X_transformed[0]):
        contributions.append(
            {
                "raw_feature": raw_name,
                "feature": get_feature_display_name(raw_name),
                "shap_value": float(shap_val),
                "abs_shap": float(abs(shap_val)),
                "value": float(feat_val),
                "direction": "Increases Risk" if shap_val > 0 else "Reduces Risk",
            }
        )

    contributions.sort(key=lambda r: r["abs_shap"], reverse=True)
    return contributions[:top_k]


def predict_single(
    customer_data: dict[str, Any],
    model_choice: str = "Best",
    with_explanation: bool = True,
) -> dict[str, Any]:
    """Predict churn probability, risk level, and top contributing factors."""
    pipeline, model_name = load_model_pipeline(model_choice)

    missing = [c for c in REQUIRED_FEATURE_COLS if c not in customer_data]
    if missing:
        raise ValueError(f"Missing input features for prediction: {missing}")

    input_df = pd.DataFrame([{c: customer_data[c] for c in REQUIRED_FEATURE_COLS}])
    prob = float(pipeline.predict_proba(input_df)[0, 1])
    pred_label = int(prob >= 0.50)
    risk_tier = classify_risk(prob)

    factors: list[dict[str, Any]] = []
    if with_explanation:
        try:
            factors = explain_single_prediction(pipeline, input_df, top_k=8)
        except Exception:
            factors = []

    return {
        "model_used": model_name,
        "churn_probability": round(prob, 4),
        "churn_probability_pct": round(prob * 100.0, 2),
        "predicted_class": pred_label,
        "prediction_label": "Likely to Churn" if pred_label == 1 else "Likely to Stay",
        "risk_tier": risk_tier,
        "top_factors": factors,
    }


def predict_batch(df: pd.DataFrame, model_choice: str = "Best") -> pd.DataFrame:
    """Score a DataFrame of customers and append probability & risk columns."""
    pipeline, model_name = load_model_pipeline(model_choice)
    missing = [c for c in REQUIRED_FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Batch input missing required columns: {missing}")

    X = df[REQUIRED_FEATURE_COLS].copy()
    probs = pipeline.predict_proba(X)[:, 1]
    out = df.copy()
    out["ModelUsed"] = model_name
    out["ChurnProbability"] = np.round(probs, 4)
    out["RiskTier"] = [classify_risk(float(p)) for p in probs]
    out["PredictedChurn"] = (probs >= 0.50).astype(int)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="CustomerGuard AI churn prediction CLI")
    parser.add_argument("--input", type=str, help="Path to CSV file for batch prediction.")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Output CSV path.")
    parser.add_argument(
        "--model",
        type=str,
        default="Best",
        choices=["Best", "Random Forest", "XGBoost"],
        help="Model to use for inference.",
    )
    args = parser.parse_args()

    if args.input:
        df = pd.read_csv(args.input)
        scored = predict_batch(df, model_choice=args.model)
        scored.to_csv(args.output, index=False)
        print(f"Scored {len(scored):,} rows using {scored['ModelUsed'].iloc[0]} -> {args.output}")
    else:
        sample = {
            "Tenure": 1,
            "PreferredLoginDevice": "Mobile Phone",
            "CityTier": 3,
            "WarehouseToHome": 18,
            "PreferredPaymentMode": "Cash on Delivery",
            "Gender": "Male",
            "HourSpendOnApp": 2,
            "NumberOfDeviceRegistered": 4,
            "PreferedOrderCat": "Mobile Phone",
            "SatisfactionScore": 2,
            "MaritalStatus": "Single",
            "NumberOfAddress": 6,
            "Complain": 1,
            "OrderAmountHikeFromlastYear": 12,
            "CouponUsed": 0,
            "OrderCount": 1,
            "DaySinceLastOrder": 10,
            "CashbackAmount": 125.0,
        }
        result = predict_single(sample, model_choice=args.model)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
