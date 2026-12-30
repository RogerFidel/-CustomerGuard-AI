"""Domain-specific feature engineering implemented as a scikit-learn transformer.

Because all transformations operate row-wise using fixed domain formulas (no target
or test-set statistics), running this inside an sklearn Pipeline prevents data leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from config import CATEGORY_REPLACEMENTS, CATEGORICAL_RAW_COLS, NUMERIC_RAW_COLS

ENGINEERED_NUMERIC_COLS = [
    "CouponUsageRate",
    "CashbackPerOrder",
    "EngagementScore",
    "IsNewCustomer",
    "RecencyToTenureRatio",
    "OrderGrowthRisk",
    "ComplaintAndLowSat",
    "OrdersPerAddress",
    "LogWarehouseToHome",
]

ENGINEERED_CATEGORICAL_COLS = [
    "TenureGroup",
]

ALL_NUMERIC_MODEL_COLS = NUMERIC_RAW_COLS + ENGINEERED_NUMERIC_COLS
ALL_CATEGORICAL_MODEL_COLS = CATEGORICAL_RAW_COLS + ENGINEERED_CATEGORICAL_COLS


class CategoryStandardizer(BaseEstimator, TransformerMixin):
    """Standardize inconsistent category labels (e.g., Phone -> Mobile Phone)."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col, mapping in CATEGORY_REPLACEMENTS.items():
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().replace(mapping)
        # Ensure consistent whitespace stripping for remaining categorical columns
        for col in CATEGORICAL_RAW_COLS:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()
        return df


class EcommerceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create behavioral, engagement, and dissatisfaction interaction features.

    Assumes raw numeric columns have already been coerced to numeric (and may
    still contain NaNs; imputation happens cleanly downstream or before calling).
    """

    def __init__(self, fill_medians: dict[str, float] | None = None):
        self.fill_medians = fill_medians

    def fit(self, X: pd.DataFrame, y=None):
        df = self._to_dataframe(X)
        self.medians_: dict[str, float] = {}
        for col in NUMERIC_RAW_COLS:
            if col in df.columns:
                series = pd.to_numeric(df[col], errors="coerce")
                med = float(series.median()) if not series.dropna().empty else 0.0
                self.medians_[col] = med
        self.modes_: dict[str, str] = {}
        for col in CATEGORICAL_RAW_COLS:
            if col in df.columns:
                mode_vals = df[col].dropna().astype(str).str.strip().mode()
                self.modes_[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else "Unknown"
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._to_dataframe(X).copy()

        # Impute strictly using training-fold medians learned in fit()
        for col in NUMERIC_RAW_COLS:
            if col not in df.columns:
                df[col] = self.medians_.get(col, 0.0)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
                    self.medians_.get(col, 0.0)
                )

        # Standardize & fill categoricals using training-fold modes learned in fit()
        for col in CATEGORICAL_RAW_COLS:
            if col not in df.columns:
                df[col] = self.modes_.get(col, "Unknown")
            else:
                s = df[col].where(df[col].notna(), self.modes_.get(col, "Unknown"))
                s = s.astype(str).str.strip()
                if col in CATEGORY_REPLACEMENTS:
                    s = s.replace(CATEGORY_REPLACEMENTS[col])
                df[col] = s

        # --- Domain-engineered features ---
        order_count_safe = np.clip(df["OrderCount"].values, 0.0, None) + 1e-5
        coupon_used = np.clip(df["CouponUsed"].values, 0.0, None)
        cashback = np.clip(df["CashbackAmount"].values, 0.0, None)
        tenure = np.clip(df["Tenure"].values, 0.0, None)
        days_since = np.clip(df["DaySinceLastOrder"].values, 0.0, None)
        num_addr = np.clip(df["NumberOfAddress"].values, 1.0, None)
        warehouse_dist = np.clip(df["WarehouseToHome"].values, 0.0, None)

        df["CouponUsageRate"] = np.clip(coupon_used / order_count_safe, 0.0, 5.0)
        df["CashbackPerOrder"] = np.clip(cashback / order_count_safe, 0.0, 500.0)
        df["EngagementScore"] = (
            np.clip(df["HourSpendOnApp"].values, 0.0, None)
            * np.clip(df["NumberOfDeviceRegistered"].values, 0.0, None)
        )
        df["IsNewCustomer"] = (tenure <= 3.0).astype(float)
        df["RecencyToTenureRatio"] = np.clip(
            days_since / (tenure * 30.0 + 1.0), 0.0, 10.0
        )
        df["OrderGrowthRisk"] = (df["OrderAmountHikeFromlastYear"].values < 13.0).astype(float)
        df["ComplaintAndLowSat"] = (
            (df["Complain"].values >= 1).astype(float)
            * (df["SatisfactionScore"].values <= 2).astype(float)
        )
        df["OrdersPerAddress"] = np.clip(df["OrderCount"].values / num_addr, 0.0, 20.0)
        df["LogWarehouseToHome"] = np.log1p(warehouse_dist)

        df["TenureGroup"] = pd.cut(
            tenure,
            bins=[-0.1, 3.0, 12.0, 24.0, np.inf],
            labels=[
                "New (0-3m)",
                "Developing (4-12m)",
                "Established (13-24m)",
                "Loyal (25m+)",
            ],
        ).astype(str)

        return df[ALL_NUMERIC_MODEL_COLS + ALL_CATEGORICAL_MODEL_COLS]

    @staticmethod
    def _to_dataframe(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        raise TypeError("EcommerceFeatureEngineer expects a pandas DataFrame input.")


def get_feature_display_name(raw_name: str) -> str:
    """Convert encoded sklearn feature names into clean readable labels."""
    name = raw_name.replace("num__", "").replace("cat__", "")
    # Tidy one-hot column naming
    mapping = {
        "PreferredLoginDevice_": "Login Device: ",
        "PreferredPaymentMode_": "Payment Mode: ",
        "PreferedOrderCat_": "Order Category: ",
        "MaritalStatus_": "Marital Status: ",
        "TenureGroup_": "Tenure Group: ",
        "Gender_": "Gender: ",
        "OrderAmountHikeFromlastYear": "Order Amount Hike (%)",
        "NumberOfDeviceRegistered": "Devices Registered",
        "HourSpendOnApp": "Hours Spent on App",
        "DaySinceLastOrder": "Days Since Last Order",
        "WarehouseToHome": "Warehouse to Home Dist.",
        "LogWarehouseToHome": "Log Warehouse Distance",
        "SatisfactionScore": "Satisfaction Score",
        "NumberOfAddress": "Saved Addresses",
        "CashbackAmount": "Cashback Amount ($)",
        "CashbackPerOrder": "Cashback per Order ($)",
        "CouponUsageRate": "Coupon Usage Rate",
        "CouponUsed": "Coupons Used",
        "OrderCount": "Order Count",
        "EngagementScore": "App Engagement Score",
        "IsNewCustomer": "New Customer (<=3m)",
        "RecencyToTenureRatio": "Recency / Tenure Ratio",
        "OrderGrowthRisk": "Low Order Growth Flag",
        "ComplaintAndLowSat": "Complaint & Low Sat.",
        "OrdersPerAddress": "Orders per Address",
        "CityTier": "City Tier",
    }
    for prefix, label in mapping.items():
        if prefix.endswith("_") and name.startswith(prefix):
            return label + name[len(prefix):]
        if name == prefix:
            return label
    return name
