"""Dataset loading, validation, cleaning, EDA analytics, and sklearn preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORY_REPLACEMENTS,
    CATEGORICAL_RAW_COLS,
    CLEANED_DATASET_CSV,
    EDA_SUMMARY_PATH,
    ID_COLUMN,
    NUMERIC_RAW_COLS,
    RAW_DATASET_CSV,
    RAW_DATASET_XLSX,
    RAW_EXCEL_SHEET,
    REQUIRED_ALL_COLS,
    REQUIRED_FEATURE_COLS,
    TARGET_COLUMN,
    ensure_directories,
)
from src.feature_engineering import (
    ALL_CATEGORICAL_MODEL_COLS,
    ALL_NUMERIC_MODEL_COLS,
    EcommerceFeatureEngineer,
)


def load_raw_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw E-Commerce Customer Churn dataset from Excel or CSV."""
    if path is not None:
        target_path = Path(path)
    elif RAW_DATASET_XLSX.exists():
        target_path = RAW_DATASET_XLSX
    elif RAW_DATASET_CSV.exists():
        target_path = RAW_DATASET_CSV
    else:
        raise FileNotFoundError(
            f"Dataset not found in {RAW_DATASET_XLSX.parent}. "
            "Please download the Kaggle E-Commerce Customer Churn dataset "
            "or upload a compatible CSV/XLSX file via the dashboard."
        )

    suffix = target_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        xl = pd.ExcelFile(target_path)
        sheet = RAW_EXCEL_SHEET if RAW_EXCEL_SHEET in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(sheet)
    elif suffix == ".csv":
        df = pd.read_csv(target_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .xlsx or .csv.")

    validate_schema(df, require_target=True)
    return df


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that required columns exist in the dataframe."""
    expected = REQUIRED_ALL_COLS if require_target else REQUIRED_FEATURE_COLS
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def clean_dataset_for_eda(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Create a human-readable cleaned copy for EDA & dashboard visualizations.

    Note: Machine learning training uses the raw feature matrix and fits all
    imputation inside the sklearn Pipeline on X_train ONLY to prevent leakage.
    """
    df = df_raw.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    # Standardize known inconsistent category labels
    for col, mapping in CATEGORY_REPLACEMENTS.items():
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace(mapping)

    for col in CATEGORICAL_RAW_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Coerce numeric columns
    for col in NUMERIC_RAW_COLS + ([TARGET_COLUMN] if TARGET_COLUMN in df.columns else []):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Median-impute only for EDA / dashboard exploration file
    for col in NUMERIC_RAW_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Derived helper columns for analytics / segmentation
    order_safe = np.clip(df["OrderCount"].values, 0.0, None) + 1e-5
    df["EngagementScore"] = df["HourSpendOnApp"] * df["NumberOfDeviceRegistered"]
    df["CouponUsageRate"] = np.clip(df["CouponUsed"] / order_safe, 0.0, 5.0)
    df["CashbackPerOrder"] = np.clip(df["CashbackAmount"] / order_safe, 0.0, 500.0)
    df["TenureGroup"] = pd.cut(
        df["Tenure"],
        bins=[-0.1, 3.0, 12.0, 24.0, np.inf],
        labels=[
            "New (0-3m)",
            "Developing (4-12m)",
            "Established (13-24m)",
            "Loyal (25m+)",
        ],
    ).astype(str)
    df["SatisfactionTier"] = pd.cut(
        df["SatisfactionScore"],
        bins=[0, 2, 3, 5],
        labels=["Low (1-2)", "Neutral (3)", "High (4-5)"],
    ).astype(str)

    return df


def save_cleaned_dataset(df_cleaned: pd.DataFrame) -> Path:
    ensure_directories()
    df_cleaned.to_csv(CLEANED_DATASET_CSV, index=False)
    return CLEANED_DATASET_CSV


def generate_eda_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> dict[str, Any]:
    """Compute Phase 3 comprehensive EDA statistics from raw & cleaned datasets."""
    total_rows, total_cols = df_raw.shape
    churn_counts = df_raw[TARGET_COLUMN].value_counts().to_dict()
    retained_n = int(churn_counts.get(0, 0))
    churned_n = int(churn_counts.get(1, 0))
    churn_rate = float(churned_n / total_rows) if total_rows else 0.0

    # Missing value analysis on raw data
    missing_rows = []
    for col in df_raw.columns:
        miss = int(df_raw[col].isnull().sum())
        if miss > 0:
            missing_rows.append(
                {
                    "column": col,
                    "missing_count": miss,
                    "missing_pct": round(100.0 * miss / total_rows, 2),
                    "dtype": str(df_raw[col].dtype),
                }
            )
    missing_rows.sort(key=lambda r: r["missing_count"], reverse=True)

    # Outlier detection via IQR on raw numeric columns
    outliers = []
    for col in NUMERIC_RAW_COLS:
        s = pd.to_numeric(df_raw[col], errors="coerce").dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lower) | (s > upper)).sum())
        outliers.append(
            {
                "column": col,
                "q1": round(q1, 2),
                "median": round(float(s.median()), 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_fence": round(lower, 2),
                "upper_fence": round(upper, 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
                "outlier_count": n_out,
                "outlier_pct": round(100.0 * n_out / len(s), 2),
            }
        )
    outliers.sort(key=lambda r: r["outlier_count"], reverse=True)

    # Correlations with Churn (numeric features)
    num_corr = (
        df_clean[NUMERIC_RAW_COLS + ["EngagementScore", "CouponUsageRate", "CashbackPerOrder", TARGET_COLUMN]]
        .corr()[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=lambda x: x.abs(), ascending=False)
    )
    corr_with_churn = {k: round(float(v), 4) for k, v in num_corr.items()}

    # Engagement & churn rate breakdown by key segments
    churn_by_complain = (
        df_clean.groupby("Complain")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
        .to_dict(orient="records")
    )
    churn_by_tenure = (
        df_clean.groupby("TenureGroup")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
        .to_dict(orient="records")
    )
    churn_by_order_cat = (
        df_clean.groupby("PreferedOrderCat")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("mean", ascending=False)
        .to_dict(orient="records")
    )
    churn_by_marital = (
        df_clean.groupby("MaritalStatus")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("mean", ascending=False)
        .to_dict(orient="records")
    )
    churn_by_payment = (
        df_clean.groupby("PreferredPaymentMode")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("mean", ascending=False)
        .to_dict(orient="records")
    )
    churn_by_sat = (
        df_clean.groupby("SatisfactionScore")[TARGET_COLUMN]
        .agg(["count", "mean"])
        .reset_index()
        .to_dict(orient="records")
    )

    # Category standardization audit
    label_fixes = {}
    for col, mapping in CATEGORY_REPLACEMENTS.items():
        label_fixes[col] = {
            "raw_unique": sorted(df_raw[col].dropna().astype(str).str.strip().unique().tolist()),
            "cleaned_unique": sorted(df_clean[col].dropna().astype(str).unique().tolist()),
            "mapping": mapping,
        }

    # Engagement summary churned vs retained
    eng_cols = [
        "Tenure",
        "HourSpendOnApp",
        "NumberOfDeviceRegistered",
        "OrderCount",
        "DaySinceLastOrder",
        "CashbackAmount",
        "SatisfactionScore",
        "EngagementScore",
        "Complain",
    ]
    eng_compare = (
        df_clean.groupby(TARGET_COLUMN)[eng_cols].mean().round(3).to_dict(orient="index")
    )

    summary = {
        "overview": {
            "total_records": int(total_rows),
            "total_columns": int(total_cols),
            "feature_columns": len(REQUIRED_FEATURE_COLS),
            "numeric_columns": len(NUMERIC_RAW_COLS),
            "categorical_columns": len(CATEGORICAL_RAW_COLS),
            "duplicate_rows": int(df_raw.duplicated().sum()),
            "duplicate_customer_ids": int(df_raw[ID_COLUMN].duplicated().sum()),
            "duplicate_feature_profiles": int(df_raw.duplicated(subset=REQUIRED_FEATURE_COLS).sum()),
            "unique_modeling_records": int(df_raw.drop_duplicates(subset=REQUIRED_FEATURE_COLS).shape[0]),
            "retained_customers": retained_n,
            "churned_customers": churned_n,
            "churn_rate_pct": round(100.0 * churn_rate, 2),
            "class_imbalance_ratio": round(retained_n / max(churned_n, 1), 2),
            "total_missing_cells": int(df_raw.isnull().sum().sum()),
        },
        "dtypes": {col: str(dtype) for col, dtype in df_raw.dtypes.items()},
        "missing_values": missing_rows,
        "category_standardization": label_fixes,
        "outliers_iqr": outliers,
        "correlations_with_churn": corr_with_churn,
        "engagement_comparison": {str(k): v for k, v in eng_compare.items()},
        "segments": {
            "by_complain": churn_by_complain,
            "by_tenure_group": churn_by_tenure,
            "by_order_category": churn_by_order_cat,
            "by_marital_status": churn_by_marital,
            "by_payment_mode": churn_by_payment,
            "by_satisfaction": churn_by_sat,
        },
    }

    ensure_directories()
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def build_preprocessor_pipeline(scale_numeric: bool = False) -> Pipeline:
    """Build a leakage-free sklearn preprocessing + feature engineering pipeline.

    All medians, modes, scalers, and one-hot categories are fitted exclusively
    on the training fold during CV / model fitting.
    """
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_transformer, ALL_NUMERIC_MODEL_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ALL_CATEGORICAL_MODEL_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        steps=[
            ("feature_engineer", EcommerceFeatureEngineer()),
            ("column_transformer", col_transformer),
        ]
    )


def extract_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Retrieve encoded output feature names from a fitted model pipeline."""
    preproc: Pipeline = fitted_pipeline.named_steps["preprocessor"]
    ct: ColumnTransformer = preproc.named_steps["column_transformer"]
    return ct.get_feature_names_out().tolist()
