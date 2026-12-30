"""Model training, hyperparameter tuning, class-imbalance handling, and SHAP."""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from config import (
    CV_FOLDS,
    ID_COLUMN,
    RANDOM_STATE,
    REQUIRED_FEATURE_COLS,
    RF_MODEL_PATH,
    SHAP_ARTIFACTS_PATH,
    SPLIT_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    XGB_MODEL_PATH,
    ensure_directories,
)
from src.feature_engineering import get_feature_display_name
from src.preprocessing import build_preprocessor_pipeline, extract_feature_names


def prepare_splits(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Perform leakage-free stratified train/test split excluding ID and target.

    Drops exact duplicate feature profiles (identical across all 18 input features
    with different CustomerIDs) before splitting so no identical profile can
    straddle the train and test sets or inflate evaluation metrics.
    """
    if TARGET_COLUMN not in df_raw.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}'.")

    raw_n = len(df_raw)
    df_unique = df_raw.drop_duplicates(subset=REQUIRED_FEATURE_COLS).reset_index(drop=True)
    dropped_dups = raw_n - len(df_unique)

    # Explicitly select ONLY input feature columns (never CustomerID or Churn)
    X = df_unique[REQUIRED_FEATURE_COLS].copy()
    y = df_unique[TARGET_COLUMN].astype(int).copy()
    customer_ids = df_unique[ID_COLUMN].copy() if ID_COLUMN in df_unique.columns else pd.Series(range(len(df_unique)))

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    ensure_directories()
    joblib.dump(
        {
            "raw_rows": raw_n,
            "dropped_feature_duplicates": dropped_dups,
            "X_train_shape": X_train.shape,
            "X_test_shape": X_test.shape,
            "y_train_counts": y_train.value_counts().to_dict(),
            "y_test_counts": y_test.value_counts().to_dict(),
            "id_test": id_test.tolist(),
        },
        SPLIT_DATA_PATH,
    )
    return X_train, X_test, y_train, y_test, id_train, id_test


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 24,
) -> dict[str, Any]:
    """Tune and train a Random Forest Classifier inside a leakage-free Pipeline."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor_pipeline(scale_numeric=False)),
            (
                "classifier",
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            ),
        ]
    )

    param_dist = {
        "classifier__n_estimators": [200, 300, 400, 500],
        "classifier__max_depth": [None, 12, 16, 20, 24],
        "classifier__min_samples_split": [2, 4, 6],
        "classifier__min_samples_leaf": [1, 2, 3],
        "classifier__max_features": ["sqrt", "log2", 0.4],
        "classifier__class_weight": ["balanced", "balanced_subsample", None],
    }

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring={
            "f1": "f1",
            "roc_auc": "roc_auc",
            "recall": "recall",
            "precision": "precision",
            "accuracy": "accuracy",
        },
        refit="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
        return_train_score=False,
    )

    t0_tune = time.perf_counter()
    search.fit(X_train, y_train)
    tuning_time = time.perf_counter() - t0_tune

    # Measure clean refit time of the winning configuration
    best_model: Pipeline = search.best_estimator_
    t0_fit = time.perf_counter()
    best_model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0_fit

    idx = search.best_index_
    cv_summary = {
        "f1_mean": float(search.cv_results_["mean_test_f1"][idx]),
        "f1_std": float(search.cv_results_["std_test_f1"][idx]),
        "roc_auc_mean": float(search.cv_results_["mean_test_roc_auc"][idx]),
        "recall_mean": float(search.cv_results_["mean_test_recall"][idx]),
        "precision_mean": float(search.cv_results_["mean_test_precision"][idx]),
        "accuracy_mean": float(search.cv_results_["mean_test_accuracy"][idx]),
    }

    ensure_directories()
    joblib.dump(best_model, RF_MODEL_PATH)

    return {
        "model_name": "Random Forest",
        "pipeline": best_model,
        "best_params": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
        "cv_summary": cv_summary,
        "fit_time_sec": round(fit_time, 3),
        "tuning_time_sec": round(tuning_time, 2),
        "model_path": str(RF_MODEL_PATH),
    }


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 30,
) -> dict[str, Any]:
    """Tune and train an XGBoost Classifier with imbalance handling."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    base_scale_pos_weight = float(neg_count / max(pos_count, 1))

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor_pipeline(scale_numeric=False)),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbosity=0,
                ),
            ),
        ]
    )

    param_dist = {
        "classifier__n_estimators": [200, 300, 400, 500],
        "classifier__max_depth": [3, 4, 5, 6, 7],
        "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
        "classifier__subsample": [0.75, 0.85, 0.95, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "classifier__min_child_weight": [1, 2, 3, 5],
        "classifier__reg_alpha": [0.0, 0.1, 0.5],
        "classifier__reg_lambda": [0.5, 1.0, 2.0, 5.0],
        "classifier__scale_pos_weight": [
            1.0,
            round(base_scale_pos_weight * 0.5, 2),
            round(base_scale_pos_weight * 0.75, 2),
            round(base_scale_pos_weight, 2),
        ],
    }

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring={
            "f1": "f1",
            "roc_auc": "roc_auc",
            "recall": "recall",
            "precision": "precision",
            "accuracy": "accuracy",
        },
        refit="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
        return_train_score=False,
    )

    t0_tune = time.perf_counter()
    search.fit(X_train, y_train)
    tuning_time = time.perf_counter() - t0_tune

    best_model: Pipeline = search.best_estimator_
    t0_fit = time.perf_counter()
    best_model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0_fit

    idx = search.best_index_
    cv_summary = {
        "f1_mean": float(search.cv_results_["mean_test_f1"][idx]),
        "f1_std": float(search.cv_results_["std_test_f1"][idx]),
        "roc_auc_mean": float(search.cv_results_["mean_test_roc_auc"][idx]),
        "recall_mean": float(search.cv_results_["mean_test_recall"][idx]),
        "precision_mean": float(search.cv_results_["mean_test_precision"][idx]),
        "accuracy_mean": float(search.cv_results_["mean_test_accuracy"][idx]),
    }

    ensure_directories()
    joblib.dump(best_model, XGB_MODEL_PATH)

    return {
        "model_name": "XGBoost",
        "pipeline": best_model,
        "best_params": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
        "cv_summary": cv_summary,
        "scale_pos_weight_baseline": round(base_scale_pos_weight, 3),
        "fit_time_sec": round(fit_time, 3),
        "tuning_time_sec": round(tuning_time, 2),
        "model_path": str(XGB_MODEL_PATH),
    }


def compute_and_save_shap_artifacts(
    best_model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    max_samples: int = 400,
) -> dict[str, Any]:
    """Compute SHAP TreeExplainer values on a stratified/random test sample."""
    import shap

    feature_names = extract_feature_names(pipeline)
    display_names = [get_feature_display_name(f) for f in feature_names]

    X_sample = X_test.sample(n=min(max_samples, len(X_test)), random_state=RANDOM_STATE)
    X_transformed = pipeline.named_steps["preprocessor"].transform(X_sample)
    estimator = pipeline.named_steps["classifier"]

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_transformed)

    # Handle RandomForest binary output (list of arrays or 3D array) vs XGBoost (2D array)
    if isinstance(shap_values, list):
        sv_pos = np.asarray(shap_values[1])
        base_val = explainer.expected_value[1]
    elif np.asarray(shap_values).ndim == 3:
        sv_pos = np.asarray(shap_values)[:, :, 1]
        base_val = explainer.expected_value[1]
    else:
        sv_pos = np.asarray(shap_values)
        base_val = explainer.expected_value

    mean_abs_shap = np.abs(sv_pos).mean(axis=0)
    shap_importance = (
        pd.DataFrame(
            {
                "raw_feature": feature_names,
                "feature": display_names,
                "mean_abs_shap": mean_abs_shap,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    artifacts = {
        "model_name": best_model_name,
        "feature_names": feature_names,
        "display_names": display_names,
        "shap_values": sv_pos,
        "X_transformed": X_transformed,
        "base_value": float(np.asarray(base_val).ravel()[0]),
        "shap_importance": shap_importance.to_dict(orient="records"),
        "sample_size": int(len(X_sample)),
    }

    ensure_directories()
    joblib.dump(artifacts, SHAP_ARTIFACTS_PATH)
    return artifacts
