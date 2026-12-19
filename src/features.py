"""Leak-free feature engineering and scikit-learn preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import INTERNET_ADDON_COLS, TENURE_BINS, TENURE_LABELS

# Columns present in the cleaned Telco dataset (after dropping customerID and Churn)
RAW_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_BINARY_INT_COLS = ["SeniorCitizen"]

ENGINEERED_NUMERIC_COLS = [
    "num_addon_services",
    "avg_monthly_charge_tenure",
    "has_streaming",
    "is_auto_pay",
]
ENGINEERED_CATEGORICAL_COLS = ["tenure_group"]

RAW_CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_FEATURE_COLS = RAW_NUMERIC_COLS + RAW_BINARY_INT_COLS + ENGINEERED_NUMERIC_COLS
CATEGORICAL_FEATURE_COLS = RAW_CATEGORICAL_COLS + ENGINEERED_CATEGORICAL_COLS


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific customer churn features without target leakage.

    Engineered features:
    - tenure_group: 12-month tenure buckets matching EDA ('0-12 mo' ... '61-72 mo').
    - num_addon_services: count of active internet add-on services (0 to 6).
    - avg_monthly_charge_tenure: TotalCharges / tenure for tenure > 0; falls back
      to MonthlyCharges for brand-new tenure == 0 customers to avoid division by zero.
    - has_streaming: 1 if subscribed to StreamingTV or StreamingMovies, else 0.
    - is_auto_pay: 1 if PaymentMethod is automatic bank transfer or credit card, else 0.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "TelcoFeatureEngineer":
        """Stateless transformer; returns self for sklearn Pipeline compatibility."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of X augmented with engineered features."""
        df = X.copy()

        # Coerce numeric inputs defensively for single-row dashboard inference
        tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0).astype(float)
        monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0).astype(float)
        total = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0).astype(float)

        df["tenure"] = tenure
        df["MonthlyCharges"] = monthly
        df["TotalCharges"] = total
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

        # Normalize redundant service labels in case raw-style values arrive at inference
        for col in INTERNET_ADDON_COLS:
            df[col] = df[col].astype(str).str.strip().replace({"No internet service": "No"})
        df["MultipleLines"] = (
            df["MultipleLines"].astype(str).str.strip().replace({"No phone service": "No"})
        )

        # 1. Tenure groups
        df["tenure_group"] = (
            pd.cut(
                tenure,
                bins=TENURE_BINS,
                labels=TENURE_LABELS,
                include_lowest=True,
            )
            .astype(str)
        )

        # 2. Count of active internet add-on services (0-6)
        addon_yes = sum((df[col] == "Yes").astype(int) for col in INTERNET_ADDON_COLS)
        df["num_addon_services"] = addon_yes.astype(int)

        # 3. Average charge per month of tenure
        df["avg_monthly_charge_tenure"] = np.where(
            tenure > 0,
            total / np.where(tenure > 0, tenure, 1.0),
            monthly,
        ).astype(float)

        # 4. Has-streaming flag
        df["has_streaming"] = (
            (df["StreamingTV"] == "Yes") | (df["StreamingMovies"] == "Yes")
        ).astype(int)

        # 5. Auto-pay flag
        df["is_auto_pay"] = (
            df["PaymentMethod"].astype(str).str.lower().str.contains("automatic", regex=False)
        ).astype(int)

        return df


def build_column_transformer() -> ColumnTransformer:
    """Build ColumnTransformer scaling numeric features and one-hot encoding categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURE_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURE_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_preprocessing_pipeline() -> Pipeline:
    """Combine TelcoFeatureEngineer and ColumnTransformer into one reusable Pipeline."""
    return Pipeline(
        steps=[
            ("features", TelcoFeatureEngineer()),
            ("preprocess", build_column_transformer()),
        ]
    )


def get_clean_feature_names(preprocessor_pipeline: Pipeline) -> list[str]:
    """Extract clean transformed feature names from a fitted preprocessing pipeline."""
    ct = preprocessor_pipeline.named_steps["preprocess"]
    names = ct.get_feature_names_out()
    return [str(n).replace("num__", "").replace("cat__", "") for n in names]
