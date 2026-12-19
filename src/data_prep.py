"""Data loading, auditing, and cleaning utilities for the IBM Telco Customer Churn dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "telco_churn_clean.csv"

ID_COL = "customerID"
TARGET_COL = "Churn"

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

TENURE_BINS = [-0.1, 12, 24, 36, 48, 60, 72]
TENURE_LABELS = ["0-12 mo", "13-24 mo", "25-36 mo", "37-48 mo", "49-60 mo", "61-72 mo"]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn CSV."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Place WA_Fn-UseC_-Telco-Customer-Churn.csv in data/raw/."
        )
    return pd.read_csv(path)


def audit_raw_data(df: pd.DataFrame) -> dict[str, Any]:
    """Run data quality checks on the raw dataset before cleaning."""
    blank_total_charges_mask = df["TotalCharges"].astype(str).str.strip() == ""
    blank_total_charges_tenures = (
        df.loc[blank_total_charges_mask, "tenure"].value_counts().to_dict()
    )

    redundant_categories: dict[str, dict[str, int]] = {}
    for col in INTERNET_ADDON_COLS:
        count = int((df[col] == "No internet service").sum())
        if count > 0:
            redundant_categories[col] = {"No internet service": count}
    phone_redundant = int((df["MultipleLines"] == "No phone service").sum())
    if phone_redundant > 0:
        redundant_categories["MultipleLines"] = {"No phone service": phone_redundant}

    # Check if "No internet service" matches InternetService == "No"
    internet_no = df["InternetService"] == "No"
    internet_mismatch = {
        col: int(((df[col] == "No internet service") != internet_no).sum())
        for col in INTERNET_ADDON_COLS
    }
    phone_mismatch = int(
        ((df["MultipleLines"] == "No phone service") != (df["PhoneService"] == "No")).sum()
    )

    # Check for unexpected whitespace in string columns
    whitespace_issues = {
        col: int((df[col].astype(str) != df[col].astype(str).str.strip()).sum())
        for col in df.select_dtypes(include=["object", "string"]).columns
        if (df[col].astype(str) != df[col].astype(str).str.strip()).any()
    }

    return {
        "shape": df.shape,
        "exact_duplicates": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[ID_COL].duplicated().sum()),
        "null_counts": df.isna().sum()[df.isna().sum() > 0].to_dict(),
        "blank_total_charges_count": int(blank_total_charges_mask.sum()),
        "blank_total_charges_tenures": blank_total_charges_tenures,
        "redundant_categories": redundant_categories,
        "internet_service_mismatches": internet_mismatch,
        "phone_service_mismatch": phone_mismatch,
        "whitespace_issues": whitespace_issues,
        "churn_value_counts": df[TARGET_COL].value_counts(dropna=False).to_dict(),
    }


def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco churn data while retaining customerID for dashboard use.

    Cleaning decisions:
    1. Strip leading/trailing whitespace across string columns.
    2. Convert TotalCharges to numeric (errors='coerce'). Blank strings occur
       exclusively for brand-new customers with tenure == 0 who have not yet
       completed a billing cycle, so they are imputed with 0.0 (consistent with
       tenure * MonthlyCharges == 0). Any unexpected missing TotalCharges with
       tenure > 0 would be imputed with tenure * MonthlyCharges.
    3. Encode target `Churn` as binary integer: 'No' -> 0, 'Yes' -> 1.
    4. Normalize redundant category labels ('No internet service' and
       'No phone service') to 'No' because the absence of internet/phone service
       is already explicitly captured by `InternetService` and `PhoneService`.
    5. Deduplicate exact rows if any exist, and assert unique `customerID`.
    6. Keep `customerID` in the processed table for dashboard lookup; modeling
       helpers drop it before fitting.
    """
    df = df_raw.copy()

    # 1. Strip whitespace in string/object columns
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()

    # 2. Convert TotalCharges to float and impute new customers (tenure == 0) with 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_tc = df["TotalCharges"].isna()
    if missing_tc.any():
        zero_tenure_mask = missing_tc & (df["tenure"] == 0)
        df.loc[zero_tenure_mask, "TotalCharges"] = 0.0

        nonzero_tenure_mask = missing_tc & (df["tenure"] > 0)
        if nonzero_tenure_mask.any():
            df.loc[nonzero_tenure_mask, "TotalCharges"] = (
                df.loc[nonzero_tenure_mask, "tenure"]
                * df.loc[nonzero_tenure_mask, "MonthlyCharges"]
            )

    df["TotalCharges"] = df["TotalCharges"].astype(float)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise").astype(float)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise").astype(int)
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)

    # 3. Encode target Churn as 0/1
    if not pd.api.types.is_numeric_dtype(df[TARGET_COL]):
        unknown_targets = set(df[TARGET_COL].unique()) - {"Yes", "No"}
        if unknown_targets:
            raise ValueError(f"Unexpected values in {TARGET_COL}: {unknown_targets}")
        df[TARGET_COL] = df[TARGET_COL].map({"No": 0, "Yes": 1}).astype(int)

    # 4. Standardize redundant category strings
    for col in INTERNET_ADDON_COLS:
        df[col] = df[col].replace({"No internet service": "No"})
    df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})

    # 5. Deduplicate and validate primary key
    df = df.drop_duplicates().reset_index(drop=True)
    if df[ID_COL].duplicated().any():
        raise ValueError(f"Duplicate {ID_COL} values remain after deduplication.")

    # Sanity checks
    assert df.isna().sum().sum() == 0, "Null values remain after cleaning."
    assert set(df[TARGET_COL].unique()).issubset({0, 1}), "Target must be binary 0/1."
    assert (df["TotalCharges"] >= 0).all(), "TotalCharges must be non-negative."

    return df


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a human-readable `tenure_bucket` column for EDA/reporting."""
    out = df.copy()
    out["tenure_bucket"] = pd.cut(
        out["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        include_lowest=True,
    )
    return out


def split_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separate modeling features (without customerID), target, and customerIDs."""
    customer_ids = df[ID_COL].copy()
    y = df[TARGET_COL].copy()
    X = df.drop(columns=[ID_COL, TARGET_COL]).copy()
    return X, y, customer_ids


def run_data_prep(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEAN_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, audit, clean, and save the processed dataset."""
    df_raw = load_raw_data(raw_path)
    audit = audit_raw_data(df_raw)
    df_clean = clean_data(df_raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_path, index=False)

    return df_clean, audit


if __name__ == "__main__":
    df_cleaned, audit_report = run_data_prep()
    print("Audit summary:")
    for key, val in audit_report.items():
        print(f"  {key}: {val}")
    print(f"\nSaved cleaned dataset: {CLEAN_DATA_PATH} | shape={df_cleaned.shape}")
    print(f"Churn rate: {df_cleaned[TARGET_COL].mean():.4%}")
    print(f"TotalCharges nulls after cleaning: {df_cleaned['TotalCharges'].isna().sum()}")
    print(f"New customers (tenure=0) count: {(df_cleaned['tenure'] == 0).sum()}")
    assert np.isclose(
        df_cleaned.loc[df_cleaned["tenure"] == 0, "TotalCharges"].sum(), 0.0
    )
