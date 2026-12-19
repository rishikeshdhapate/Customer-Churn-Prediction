"""Tests for retention tier assignment, rule-based actions, and revenue math."""

from __future__ import annotations

import pandas as pd
import pytest

from src.retention import apply_retention_economics, assign_risk_tier


def test_assign_risk_tier_respects_thresholds_and_validation() -> None:
    assert assign_risk_tier([0.05, 0.30, 0.59, 0.60, 0.95]).tolist() == [
        "Low",
        "Medium",
        "Medium",
        "High",
        "High",
    ]
    assert assign_risk_tier([0.2, 0.5, 0.8], high_threshold=0.75, medium_threshold=0.40).tolist() == [
        "Low",
        "Medium",
        "High",
    ]
    with pytest.raises(ValueError):
        assign_risk_tier([0.5], high_threshold=0.3, medium_threshold=0.6)


def test_apply_retention_economics_and_rules() -> None:
    df = pd.DataFrame(
        [
            {
                "customerID": "C-1",
                "churn_probability": 0.80,
                "MonthlyCharges": 100.0,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "TechSupport": "No",
                "OnlineSecurity": "No",
                "PaymentMethod": "Electronic check",
                "tenure": 2,
                "SeniorCitizen": 1,
                "top_reason_1": "On a month-to-month contract",
                "top_reason_2": "Tenure: 2 months",
                "top_reason_3": "Has fiber optic internet",
            },
            {
                "customerID": "C-2",
                "churn_probability": 0.10,
                "MonthlyCharges": 50.0,
                "Contract": "Two year",
                "InternetService": "DSL",
                "TechSupport": "Yes",
                "OnlineSecurity": "Yes",
                "PaymentMethod": "Credit card (automatic)",
                "tenure": 60,
                "SeniorCitizen": 0,
                "top_reason_1": "",
                "top_reason_2": "",
                "top_reason_3": "",
            },
        ]
    )
    out = apply_retention_economics(
        df,
        high_threshold=0.60,
        medium_threshold=0.30,
        retention_success_rate=0.25,
        discount_pct=0.05,
        offer_cost_usd=20.0,
        target_tiers=("High", "Medium"),
    )

    # C-1: annual_value = 1200, rev_at_risk = 960, gross = 240, cost = 20 + 48 = 68, net = 172
    c1 = out.iloc[0]
    assert c1["risk_tier"] == "High"
    assert c1["revenue_at_risk"] == pytest.approx(960.0)
    assert c1["gross_revenue_saved"] == pytest.approx(240.0)
    assert c1["estimated_offer_cost"] == pytest.approx(68.0)
    assert c1["estimated_revenue_saved"] == pytest.approx(172.0)
    assert c1["primary_action_category"] == "Contract Upgrade"
    assert c1["num_rules_triggered"] >= 4

    # C-2: Low risk -> untargeted, zero offer cost and savings
    c2 = out.iloc[1]
    assert c2["risk_tier"] == "Low"
    assert c2["targeted"] == 0
    assert c2["estimated_offer_cost"] == 0.0
    assert c2["estimated_revenue_saved"] == 0.0
