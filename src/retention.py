"""Configurable risk tiering, rule-based retention playbooks, and revenue-at-risk scoring."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import CLEAN_DATA_PATH, ID_COL, TARGET_COL, split_features_target
from src.explain import CUSTOMER_EXPLANATIONS_PATH

PIPELINE_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
RETENTION_PLAN_PATH = PROJECT_ROOT / "data" / "processed" / "retention_plan.csv"

DEFAULT_HIGH_THRESHOLD = 0.60
DEFAULT_MEDIUM_THRESHOLD = 0.30
DEFAULT_HIGH_CHARGE_THRESHOLD = 70.0
DEFAULT_RETENTION_SUCCESS_RATE = 0.25
DEFAULT_DISCOUNT_PCT = 0.05
DEFAULT_OFFER_COST_USD = 15.0
DEFAULT_TARGET_TIERS = ("High", "Medium")


def assign_risk_tier(
    probabilities: pd.Series | np.ndarray,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_THRESHOLD,
) -> pd.Series:
    """Assign each customer a configurable churn risk tier: High, Medium, or Low."""
    if not (0.0 <= medium_threshold < high_threshold <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0 <= medium < high <= 1; got "
            f"medium={medium_threshold}, high={high_threshold}."
        )
    probs = np.asarray(probabilities, dtype=float)
    tiers = np.where(
        probs >= high_threshold,
        "High",
        np.where(probs >= medium_threshold, "Medium", "Low"),
    )
    return pd.Series(tiers, name="risk_tier")


def recommend_actions_for_row(
    row: pd.Series,
    high_charge_threshold: float = DEFAULT_HIGH_CHARGE_THRESHOLD,
    risk_tier: str | None = None,
) -> dict[str, Any]:
    """Generate rule-based retention actions driven by customer profile and top SHAP drivers.

    Rules checked (in business-priority order, boosted when aligned with top SHAP reasons):
    1. Month-to-month contract + high monthly charges -> discounted 1-year contract
    2. Fiber optic + no TechSupport or no OnlineSecurity -> free support/security bundle
    3. Electronic check payer -> incentivize auto-pay enrollment
    4. Short tenure (<6 months) -> proactive onboarding / welcome call
    5. Senior citizen with no TechSupport -> priority senior support plan
    Fallback rules for remaining Medium/High risk accounts:
    6. Month-to-month contract (lower bill) -> 1-year loyalty upgrade offer
    7. High monthly charges -> proactive plan-rightsizing review
    """
    tier = risk_tier if risk_tier is not None else str(row.get("risk_tier", "Medium"))
    if tier == "Low":
        return {
            "primary_action_category": "Monitor Only",
            "primary_action": "No paid offer needed — maintain standard engagement",
            "all_recommended_actions": "No paid offer needed — maintain standard engagement",
            "num_rules_triggered": 0,
        }

    contract = str(row.get("Contract", ""))
    internet = str(row.get("InternetService", ""))
    tech_support = str(row.get("TechSupport", "No"))
    online_security = str(row.get("OnlineSecurity", "No"))
    payment_method = str(row.get("PaymentMethod", ""))
    tenure = float(row.get("tenure", 0))
    monthly_charges = float(row.get("MonthlyCharges", 0.0))
    senior_citizen = int(row.get("SeniorCitizen", 0))

    # Concatenate top SHAP reason text to boost rule priority when confirmed by model explanation
    reasons_text = " | ".join(
        str(row.get(col, "")).lower()
        for col in ("top_reason_1", "top_reason_2", "top_reason_3")
    )

    candidates: list[tuple[int, str, str]] = []

    # Rule 1: Month-to-month + high charges -> discounted 1-year contract
    if contract == "Month-to-month" and monthly_charges >= high_charge_threshold:
        boost = 20 if "month-to-month" in reasons_text else 0
        candidates.append(
            (
                100 + boost,
                "Contract Upgrade",
                "Offer a discounted 1-year contract (loyalty rate lock)",
            )
        )

    # Rule 2: Fiber optic + missing TechSupport or OnlineSecurity -> free support bundle
    if internet == "Fiber optic" and (tech_support != "Yes" or online_security != "Yes"):
        boost = 20 if "fiber optic" in reasons_text else 0
        missing = []
        if tech_support != "Yes":
            missing.append("Tech Support")
        if online_security != "Yes":
            missing.append("Online Security")
        missing_str = " & ".join(missing)
        candidates.append(
            (
                90 + boost,
                "Support Bundle",
                f"Offer a free 3-month {missing_str} bundle",
            )
        )

    # Rule 3: Electronic check payer -> incentivize auto-pay
    if payment_method == "Electronic check":
        boost = 20 if "electronic check" in reasons_text else 0
        candidates.append(
            (
                80 + boost,
                "Auto-Pay Migration",
                "Incentivize switch to auto-pay (credit card or bank transfer)",
            )
        )

    # Rule 4: Short tenure (<6 months) -> onboarding / welcome call
    if tenure < 6:
        boost = 20 if "tenure" in reasons_text else 0
        candidates.append(
            (
                75 + boost,
                "Onboarding Call",
                "Schedule a proactive onboarding & welcome check-in call",
            )
        )

    # Rule 5: Senior citizen with no TechSupport -> priority support plan
    if senior_citizen == 1 and tech_support != "Yes":
        boost = 15 if "senior" in reasons_text or "tech support" in reasons_text else 0
        candidates.append(
            (
                70 + boost,
                "Senior Support Plan",
                "Offer priority senior support plan with dedicated callback",
            )
        )

    # Fallback Rule 6: Month-to-month with lower charges
    if contract == "Month-to-month" and monthly_charges < high_charge_threshold:
        candidates.append(
            (
                50,
                "Contract Upgrade",
                "Propose 1-year contract upgrade with loyalty perk",
            )
        )

    # Fallback Rule 7: High charges without other specific trigger
    if monthly_charges >= high_charge_threshold and not candidates:
        candidates.append(
            (
                40,
                "Plan Review",
                "Run proactive bill & plan-rightsizing review",
            )
        )

    if not candidates:
        return {
            "primary_action_category": "Loyalty Check-In",
            "primary_action": "Send personalized appreciation check-in & usage review",
            "all_recommended_actions": "Send personalized appreciation check-in & usage review",
            "num_rules_triggered": 1,
        }

    candidates.sort(key=lambda item: item[0], reverse=True)
    primary_cat = candidates[0][1]
    primary_action = candidates[0][2]
    all_actions = " | ".join(action for _, _, action in candidates)
    return {
        "primary_action_category": primary_cat,
        "primary_action": primary_action,
        "all_recommended_actions": all_actions,
        "num_rules_triggered": len(candidates),
    }


def apply_retention_economics(
    df: pd.DataFrame,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_THRESHOLD,
    retention_success_rate: float = DEFAULT_RETENTION_SUCCESS_RATE,
    discount_pct: float = DEFAULT_DISCOUNT_PCT,
    offer_cost_usd: float = DEFAULT_OFFER_COST_USD,
    target_tiers: Sequence[str] = DEFAULT_TARGET_TIERS,
    high_charge_threshold: float = DEFAULT_HIGH_CHARGE_THRESHOLD,
) -> pd.DataFrame:
    """Apply configurable risk tiers, financial projections, and recommended actions.

    Financial formulas:
      - annual_value = MonthlyCharges * 12
      - revenue_at_risk = churn_probability * annual_value
      - Targeted if risk_tier in `target_tiers`
      - For targeted customers:
          - gross_revenue_saved = revenue_at_risk * retention_success_rate
          - estimated_offer_cost = offer_cost_usd + (revenue_at_risk * discount_pct)
          - estimated_revenue_saved = gross_revenue_saved - estimated_offer_cost
      - For non-targeted customers:
          - gross_revenue_saved = 0, estimated_offer_cost = 0, estimated_revenue_saved = 0
    """
    out = df.copy()
    out["risk_tier"] = assign_risk_tier(
        out["churn_probability"],
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
    ).values

    out["annual_value"] = (out["MonthlyCharges"].astype(float) * 12.0).round(2)
    out["revenue_at_risk"] = (
        out["churn_probability"].astype(float) * out["annual_value"]
    ).round(2)

    is_targeted = out["risk_tier"].isin(set(target_tiers))
    out["targeted"] = is_targeted.astype(int)

    gross_saved = np.where(
        is_targeted, out["revenue_at_risk"] * float(retention_success_rate), 0.0
    )
    offer_cost = np.where(
        is_targeted,
        float(offer_cost_usd) + out["revenue_at_risk"] * float(discount_pct),
        0.0,
    )
    net_saved = gross_saved - offer_cost

    out["gross_revenue_saved"] = np.round(gross_saved, 2)
    out["estimated_offer_cost"] = np.round(offer_cost, 2)
    out["estimated_revenue_saved"] = np.round(net_saved, 2)

    # Generate rule-based recommendations
    action_dicts = [
        recommend_actions_for_row(
            row,
            high_charge_threshold=high_charge_threshold,
            risk_tier=str(row["risk_tier"]),
        )
        for _, row in out.iterrows()
    ]
    action_df = pd.DataFrame(action_dicts, index=out.index)
    for col in action_df.columns:
        out[col] = action_df[col]

    return out


def summarize_retention_plan(df_plan: pd.DataFrame) -> dict[str, Any]:
    """Compute portfolio-level KPIs and breakdowns by risk tier and action category."""
    tier_order = ["High", "Medium", "Low"]
    tier_summary = (
        df_plan.groupby("risk_tier")
        .agg(
            customers=(ID_COL, "count"),
            actual_churn_rate=(TARGET_COL, "mean") if TARGET_COL in df_plan.columns else ("churn_probability", "mean"),
            avg_churn_prob=("churn_probability", "mean"),
            revenue_at_risk=("revenue_at_risk", "sum"),
            gross_revenue_saved=("gross_revenue_saved", "sum"),
            estimated_offer_cost=("estimated_offer_cost", "sum"),
            estimated_revenue_saved=("estimated_revenue_saved", "sum"),
        )
        .reindex(tier_order)
        .fillna(0.0)
    )

    action_summary = (
        df_plan[df_plan["targeted"] == 1]
        .groupby("primary_action_category")
        .agg(
            customers=(ID_COL, "count"),
            revenue_at_risk=("revenue_at_risk", "sum"),
            estimated_revenue_saved=("estimated_revenue_saved", "sum"),
        )
        .sort_values("revenue_at_risk", ascending=False)
    )

    total_offer_cost = float(df_plan["estimated_offer_cost"].sum())
    total_net_saved = float(df_plan["estimated_revenue_saved"].sum())
    return {
        "total_customers": int(len(df_plan)),
        "targeted_customers": int(df_plan["targeted"].sum()),
        "total_revenue_at_risk": round(float(df_plan["revenue_at_risk"].sum()), 2),
        "total_gross_saved": round(float(df_plan["gross_revenue_saved"].sum()), 2),
        "total_offer_cost": round(total_offer_cost, 2),
        "total_net_saved": round(total_net_saved, 2),
        "roi_pct": round((total_net_saved / total_offer_cost * 100) if total_offer_cost > 0 else 0.0, 2),
        "tier_summary": tier_summary,
        "action_summary": action_summary,
    }


def build_and_save_retention_plan(
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_THRESHOLD,
    retention_success_rate: float = DEFAULT_RETENTION_SUCCESS_RATE,
    discount_pct: float = DEFAULT_DISCOUNT_PCT,
    offer_cost_usd: float = DEFAULT_OFFER_COST_USD,
    target_tiers: Sequence[str] = DEFAULT_TARGET_TIERS,
    high_charge_threshold: float = DEFAULT_HIGH_CHARGE_THRESHOLD,
    output_path: Path = RETENTION_PLAN_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score all cleaned customers, attach SHAP explanations, apply retention logic, and save CSV."""
    df_clean = pd.read_csv(CLEAN_DATA_PATH)
    pipeline = joblib.load(PIPELINE_PATH)
    X_all, _, _ = split_features_target(df_clean)

    df_scored = df_clean.copy()
    df_scored["churn_probability"] = np.round(pipeline.predict_proba(X_all)[:, 1], 6)

    if CUSTOMER_EXPLANATIONS_PATH.exists():
        exp_cols = [
            ID_COL,
            "top_reason_1",
            "top_reason_1_shap",
            "top_reason_2",
            "top_reason_2_shap",
            "top_reason_3",
            "top_reason_3_shap",
            "protective_factor",
            "protective_factor_shap",
        ]
        exp_df = pd.read_csv(CUSTOMER_EXPLANATIONS_PATH)[exp_cols]
        df_scored = df_scored.merge(exp_df, on=ID_COL, how="left")

    df_plan = apply_retention_economics(
        df_scored,
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
        retention_success_rate=retention_success_rate,
        discount_pct=discount_pct,
        offer_cost_usd=offer_cost_usd,
        target_tiers=target_tiers,
        high_charge_threshold=high_charge_threshold,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_plan.to_csv(output_path, index=False)
    summary = summarize_retention_plan(df_plan)
    return df_plan, summary


if __name__ == "__main__":
    plan_df, stats = build_and_save_retention_plan()
    print(f"Saved retention plan: {RETENTION_PLAN_PATH} | shape={plan_df.shape}")
    print("\n=== PORTFOLIO SUMMARY (Default: High>=0.60, Med>=0.30, Success=25%, Discount=5%, Offer=$15) ===")
    print(f"  Total customers:       {stats['total_customers']:,}")
    print(f"  Targeted (High+Med):   {stats['targeted_customers']:,}")
    print(f"  Total Revenue at Risk: ${stats['total_revenue_at_risk']:,.2f}")
    print(f"  Gross Revenue Saved:   ${stats['total_gross_saved']:,.2f}")
    print(f"  Estimated Offer Cost:  ${stats['total_offer_cost']:,.2f}")
    print(f"  Est. Net Rev Saved:    ${stats['total_net_saved']:,.2f}  (ROI: {stats['roi_pct']:.1f}%)")

    print("\n=== BREAKDOWN BY RISK TIER ===")
    print(stats["tier_summary"].round(2).to_string())

    print("\n=== TARGETED CUSTOMERS BY PRIMARY ACTION ===")
    print(stats["action_summary"].round(2).to_string())

    print("\n=== SAMPLE HIGH-RISK RECOMMENDATIONS ===")
    cols = [
        ID_COL,
        "churn_probability",
        "risk_tier",
        "revenue_at_risk",
        "estimated_revenue_saved",
        "primary_action",
    ]
    print(plan_df.sort_values("revenue_at_risk", ascending=False)[cols].head(5).to_string(index=False))
