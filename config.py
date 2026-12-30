"""Central configuration for CustomerGuard AI."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = PROJECT_ROOT / "assets"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

RAW_DATASET_XLSX = RAW_DATA_DIR / "ecommerce_churn_raw.xlsx"
RAW_DATASET_CSV = RAW_DATA_DIR / "ecommerce_churn_raw.csv"
RAW_EXCEL_SHEET = "E Comm"
CLEANED_DATASET_CSV = PROCESSED_DATA_DIR / "ecommerce_churn_cleaned.csv"

# Model & artifact paths
RF_MODEL_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_pipeline.joblib"
BEST_MODEL_META_PATH = MODELS_DIR / "best_model_meta.json"
MODEL_COMPARISON_CSV = MODELS_DIR / "model_comparison.csv"
MODEL_COMPARISON_JSON = MODELS_DIR / "model_comparison.json"
FEATURE_IMPORTANCES_CSV = MODELS_DIR / "feature_importances.csv"
SHAP_ARTIFACTS_PATH = MODELS_DIR / "shap_artifacts.joblib"
SPLIT_DATA_PATH = PROCESSED_DATA_DIR / "train_test_splits.joblib"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
COMPARISON_REPORT_PATH = REPORTS_DIR / "model_comparison_report.md"

# Dataset schema
ID_COLUMN = "CustomerID"
TARGET_COLUMN = "Churn"

NUMERIC_RAW_COLS = [
    "Tenure",
    "CityTier",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

CATEGORICAL_RAW_COLS = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
]

REQUIRED_FEATURE_COLS = NUMERIC_RAW_COLS + CATEGORICAL_RAW_COLS
REQUIRED_ALL_COLS = [ID_COLUMN, TARGET_COLUMN] + REQUIRED_FEATURE_COLS

# Deterministic category standardization mappings
CATEGORY_REPLACEMENTS = {
    "PreferredLoginDevice": {
        "Phone": "Mobile Phone",
    },
    "PreferredPaymentMode": {
        "CC": "Credit Card",
        "COD": "Cash on Delivery",
    },
    "PreferedOrderCat": {
        "Mobile": "Mobile Phone",
    },
}

# Reproducibility & split settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Churn risk probability tiers
RISK_LOW_THRESHOLD = 0.35
RISK_HIGH_THRESHOLD = 0.65

# Visual theme palette (Dark Navy / Black + Purple & Electric Blue)
THEME = {
    "bg_dark": "#060812",
    "bg_navy": "#0B1021",
    "surface": "#11172E",
    "surface_alt": "#161E3A",
    "border": "#232E54",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "accent_purple": "#8B5CF6",
    "accent_blue": "#3B82F6",
    "accent_cyan": "#06B6D4",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "retained": "#3B82F6",
    "churned": "#A855F7",
}

DATASET_SOURCE_INFO = {
    "name": "E-Commerce Customer Churn Dataset (Kaggle Benchmark)",
    "source_url": "https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction",
    "mirror_url": "https://github.com/Leangonplu/Ecommerce_Customer_Churn_Analysis_and_Prediction/raw/main/E%20Commerce%20Dataset.xlsx",
    "records": 5630,
    "features": 18,
    "target": "Churn (0 = Retained / Active, 1 = Churned)",
}


def ensure_directories() -> None:
    """Create required project directories if missing."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        ASSETS_DIR,
        NOTEBOOKS_DIR,
        SCREENSHOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
