"""Tests for feature engineering, saved prediction pipeline, and SHAP explainability."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_prep import CLEAN_DATA_PATH, ID_COL, split_features_target
from src.explain import explain_single_customer
from src.features import TelcoFeatureEngineer, build_preprocessing_pipeline, get_clean_feature_names

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def _sample_customer_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.0,
                "TotalCharges": 95.0,
            },
            {
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 65,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 60.0,
                "TotalCharges": 3900.0,
            },
        ]
    )


def test_feature_engineer_creates_expected_columns_and_values() -> None:
    df = _sample_customer_df()
    # Add tenure == 0 edge case
    zero_row = df.iloc[[0]].copy()
    zero_row["tenure"] = 0
    zero_row["TotalCharges"] = 0.0
    combined = pd.concat([df, zero_row], ignore_index=True)

    eng = TelcoFeatureEngineer().fit_transform(combined)
    expected_cols = {
        "tenure_group",
        "num_addon_services",
        "avg_monthly_charge_tenure",
        "has_streaming",
        "is_auto_pay",
    }
    assert expected_cols.issubset(eng.columns)
    assert eng.loc[0, "num_addon_services"] == 2
    assert eng.loc[1, "num_addon_services"] == 4
    assert eng.loc[0, "has_streaming"] == 1
    assert eng.loc[1, "has_streaming"] == 0
    assert eng.loc[0, "is_auto_pay"] == 0
    assert eng.loc[1, "is_auto_pay"] == 1
    # tenure == 0 falls back safely to MonthlyCharges (no NaN / inf)
    assert eng.loc[2, "avg_monthly_charge_tenure"] == 95.0
    assert np.isfinite(eng["avg_monthly_charge_tenure"]).all()


def test_preprocessing_pipeline_handles_unknown_categories_without_nans() -> None:
    df_clean = pd.read_csv(CLEAN_DATA_PATH)
    X, _, _ = split_features_target(df_clean)
    prep = build_preprocessing_pipeline()
    prep.fit(X.iloc[:500])

    unseen = _sample_customer_df().iloc[[0]].copy()
    unseen["PaymentMethod"] = "Crypto wallet"  # unseen category
    transformed = prep.transform(unseen)

    assert transformed.shape == (1, len(get_clean_feature_names(prep)))
    assert np.isfinite(transformed).all()


def test_saved_pipeline_and_metrics_integrity() -> None:
    assert PIPELINE_PATH.exists()
    assert METRICS_PATH.exists()

    pipeline = joblib.load(PIPELINE_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    assert metrics["selected_model"]["name"] in {"Logistic Regression", "Random Forest", "XGBoost"}
    assert 0.0 < metrics["selected_model"]["decision_threshold"] < 1.0
    assert metrics["selected_model"]["test_metrics_default_0_50"]["roc_auc"] > 0.80

    sample = _sample_customer_df()
    probas = pipeline.predict_proba(sample)[:, 1]
    assert probas.shape == (2,)
    assert np.all((probas >= 0.0) & (probas <= 1.0))
    # High-risk profile must score substantially higher than loyal 2-year DSL customer
    assert probas[0] > probas[1]

    # Single-row inference matches batch inference
    single_prob = float(pipeline.predict_proba(sample.iloc[[0]])[0, 1])
    assert np.isclose(single_prob, probas[0], atol=1e-6)


def test_customer_shap_explanation_returns_distinct_top_reasons() -> None:
    import shap

    pipeline = joblib.load(PIPELINE_PATH)
    sample = _sample_customer_df().iloc[[0]]
    X_eng = pipeline.named_steps["features"].transform(sample)
    X_trans_arr = pipeline.named_steps["preprocess"].transform(X_eng)
    feature_names = get_clean_feature_names(pipeline)
    X_trans_df = pd.DataFrame(X_trans_arr, columns=feature_names)

    explainer = shap.TreeExplainer(pipeline.named_steps["clf"])
    raw_shap = explainer.shap_values(X_trans_arr)
    shap_row = raw_shap[1][0] if isinstance(raw_shap, list) else raw_shap[0]

    exp = explain_single_customer(shap_row, X_eng.iloc[0], X_trans_df.iloc[0], feature_names, top_k=3)
    reasons = exp["top_risk_reasons"]
    assert len(reasons) == 3
    assert all(r["shap_value"] > 0 for r in reasons)
    assert len({r["reason"] for r in reasons}) == 3
