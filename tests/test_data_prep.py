"""Unit tests for raw data loading, auditing, cleaning, and feature/target separation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_prep import (
    CLEAN_DATA_PATH,
    ID_COL,
    INTERNET_ADDON_COLS,
    RAW_DATA_PATH,
    TARGET_COL,
    add_tenure_bucket,
    audit_raw_data,
    clean_data,
    load_raw_data,
    split_features_target,
)


def _make_sample_raw_df() -> pd.DataFrame:
    """Create a tiny representative raw dataframe matching the Telco schema."""
    return pd.DataFrame(
        [
            {
                "customerID": "0001-TESTA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 52.50,
                "TotalCharges": " ",  # blank string for tenure == 0
                "Churn": "No",
            },
            {
                "customerID": "0002-TESTB",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 5,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 25.00,
                "TotalCharges": "125.0",
                "Churn": "Yes",
            },
        ]
    )


def test_clean_data_handles_blank_total_charges_and_categories() -> None:
    raw = _make_sample_raw_df()
    # Include an exact duplicate row to confirm deduplication works
    raw_with_dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)

    cleaned = clean_data(raw_with_dup)

    assert len(cleaned) == 2
    assert cleaned.isna().sum().sum() == 0
    assert cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"].iloc[0] == 0.0
    assert cleaned.loc[cleaned["tenure"] == 5, "TotalCharges"].iloc[0] == 125.0
    assert set(cleaned[TARGET_COL].unique()) == {0, 1}
    assert cleaned["MultipleLines"].eq("No phone service").sum() == 0
    for col in INTERNET_ADDON_COLS:
        assert cleaned[col].eq("No internet service").sum() == 0


def test_clean_data_rejects_unknown_target_label() -> None:
    raw = _make_sample_raw_df()
    raw.loc[0, TARGET_COL] = "Maybe"
    with pytest.raises(ValueError, match="Unexpected values"):
        clean_data(raw)


def test_split_features_target_drops_id_and_target() -> None:
    cleaned = clean_data(_make_sample_raw_df())
    X, y, ids = split_features_target(cleaned)

    assert ID_COL not in X.columns
    assert TARGET_COL not in X.columns
    assert len(X) == len(y) == len(ids) == 2
    assert ids.iloc[0] == "0001-TESTA"


def test_add_tenure_bucket_assigns_expected_labels() -> None:
    cleaned = clean_data(_make_sample_raw_df())
    bucketed = add_tenure_bucket(cleaned)
    assert "tenure_bucket" in bucketed.columns
    assert (bucketed["tenure_bucket"].astype(str) == "0-12 mo").all()


def test_real_dataset_audit_and_clean_outputs() -> None:
    df_raw = load_raw_data(RAW_DATA_PATH)
    audit = audit_raw_data(df_raw)
    assert audit["shape"] == (7043, 21)
    assert audit["exact_duplicates"] == 0
    assert audit["duplicate_customer_ids"] == 0
    assert audit["blank_total_charges_count"] == 11
    assert audit["blank_total_charges_tenures"] == {0: 11}
    assert audit["phone_service_mismatch"] == 0
    assert all(v == 0 for v in audit["internet_service_mismatches"].values())

    assert CLEAN_DATA_PATH.exists()
    df_clean = pd.read_csv(CLEAN_DATA_PATH)
    assert df_clean.shape == (7043, 21)
    assert df_clean.isna().sum().sum() == 0
    assert set(df_clean[TARGET_COL].unique()) == {0, 1}
    assert (df_clean.loc[df_clean["tenure"] == 0, "TotalCharges"] == 0.0).all()
