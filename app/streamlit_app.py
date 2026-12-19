"""Interactive Customer Churn Prediction & Retention Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import ID_COL, INTERNET_ADDON_COLS, TARGET_COL, add_tenure_bucket
from src.explain import explain_single_customer
from src.features import get_clean_feature_names
from src.retention import (
    DEFAULT_DISCOUNT_PCT,
    DEFAULT_HIGH_CHARGE_THRESHOLD,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_MEDIUM_THRESHOLD,
    DEFAULT_OFFER_COST_USD,
    DEFAULT_RETENTION_SUCCESS_RATE,
    DEFAULT_TARGET_TIERS,
    RETENTION_PLAN_PATH,
    apply_retention_economics,
    assign_risk_tier,
    recommend_actions_for_row,
    summarize_retention_plan,
)

PIPELINE_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
TEST_PRED_PATH = PROJECT_ROOT / "data" / "processed" / "test_predictions.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Consistent semantic color palette
COLOR_HIGH = "#D64545"    # Red = High risk / Churned
COLOR_MED = "#D97706"     # Amber = Medium risk
COLOR_LOW = "#2F855A"     # Green = Low risk / Retained / Protective
COLOR_BLUE = "#2B6CB0"    # Neutral accent
COLOR_SLATE = "#4A5568"

TIER_COLORS = {"High": COLOR_HIGH, "Medium": COLOR_MED, "Low": COLOR_LOW}
TIER_ORDER = ["High", "Medium", "Low"]

st.set_page_config(
    page_title="Customer Churn & Retention Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #64748B;
        margin-top: 0.25rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #FFFFFF;
    }
    .badge-high {background-color: #D64545;}
    .badge-medium {background-color: #D97706;}
    .badge-low {background-color: #2F855A;}
    .section-note {
        background: #F8FAFC;
        border-left: 4px solid #2B6CB0;
        padding: 0.75rem 1rem;
        border-radius: 4px;
        font-size: 0.90rem;
        color: #334155;
        margin: 0.6rem 0 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi(label: str, value: str, sub: str = "", accent: str = "#0F172A") -> None:
    """Render a clean styled KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {accent};">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(tier: str) -> str:
    cls = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(tier, "badge-medium")
    return f'<span class="risk-badge {cls}">{tier} Risk</span>'


@st.cache_resource(show_spinner=False)
def load_pipeline_and_explainer():
    pipeline = joblib.load(PIPELINE_PATH)
    explainer = shap.TreeExplainer(pipeline.named_steps["clf"])
    feature_names = get_clean_feature_names(pipeline)
    return pipeline, explainer, feature_names


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any]:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_retention_plan() -> pd.DataFrame:
    df = pd.read_csv(RETENTION_PLAN_PATH)
    df = add_tenure_bucket(df)
    df["SeniorCitizenLabel"] = df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    return df


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(TEST_PRED_PATH)


@st.cache_data(show_spinner=False)
def recompute_plan(
    high_threshold: float,
    medium_threshold: float,
    retention_success_rate: float,
    discount_pct: float,
    offer_cost_usd: float,
    target_tiers: tuple[str, ...],
) -> pd.DataFrame:
    base_df = load_retention_plan()
    keep_cols = [
        c
        for c in base_df.columns
        if c
        not in (
            "risk_tier",
            "annual_value",
            "revenue_at_risk",
            "targeted",
            "gross_revenue_saved",
            "estimated_offer_cost",
            "estimated_revenue_saved",
            "primary_action_category",
            "primary_action",
            "all_recommended_actions",
            "num_rules_triggered",
        )
    ]
    return apply_retention_economics(
        base_df[keep_cols],
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
        retention_success_rate=retention_success_rate,
        discount_pct=discount_pct,
        offer_cost_usd=offer_cost_usd,
        target_tiers=target_tiers,
        high_charge_threshold=DEFAULT_HIGH_CHARGE_THRESHOLD,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=25, t=55, b=65),
        title_font=dict(size=15),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def make_segment_churn_chart(df: pd.DataFrame, col: str, title: str, order: list[str] | None = None) -> go.Figure:
    grp = (
        df.groupby(col, observed=False)
        .agg(total=(ID_COL, "count"), churned=(TARGET_COL, "sum"), rate=(TARGET_COL, "mean"))
        .reset_index()
    )
    grp["rate_pct"] = grp["rate"] * 100
    grp[col] = grp[col].astype(str)
    if order is not None:
        grp[col] = pd.Categorical(grp[col], categories=order, ordered=True)
        grp = grp.sort_values(col)
    else:
        grp = grp.sort_values("rate_pct", ascending=False)

    overall_pct = df[TARGET_COL].mean() * 100
    colors = [
        COLOR_HIGH if r >= overall_pct + 8 else (COLOR_MED if r >= overall_pct - 5 else COLOR_LOW)
        for r in grp["rate_pct"]
    ]
    fig = go.Figure(
        go.Bar(
            x=grp[col].astype(str),
            y=grp["rate_pct"],
            marker_color=colors,
            text=[f"{r:.1f}%" for r in grp["rate_pct"]],
            textposition="outside",
            customdata=np.stack([grp["churned"], grp["total"]], axis=-1),
            hovertemplate="<b>%{x}</b><br>Churn rate: %{y:.1f}%<br>Churned: %{customdata[0]:,} / %{customdata[1]:,}<extra></extra>",
        )
    )
    fig.add_hline(
        y=overall_pct,
        line_dash="dash",
        line_color=COLOR_SLATE,
        annotation_text=f"Avg {overall_pct:.1f}%",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        yaxis_title="Churn Rate (%)",
        yaxis_range=[0, max(58, grp["rate_pct"].max() + 12)],
        xaxis_title="",
    )
    return style_plotly(fig, height=340)


def make_probability_gauge(prob: float, high_thr: float, med_thr: float) -> go.Figure:
    color = COLOR_HIGH if prob >= high_thr else (COLOR_MED if prob >= med_thr else COLOR_LOW)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 34, "color": color}},
            title={"text": "Predicted Churn Probability", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": color, "thickness": 0.30},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, med_thr * 100], "color": "rgba(47, 133, 90, 0.16)"},
                    {"range": [med_thr * 100, high_thr * 100], "color": "rgba(217, 119, 6, 0.18)"},
                    {"range": [high_thr * 100, 100], "color": "rgba(214, 69, 69, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": high_thr * 100,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def make_customer_shap_chart(reasons: list[dict[str, Any]], protective: dict[str, Any] | None) -> go.Figure:
    items = list(reasons)
    if protective:
        items.append(protective)
    if not items:
        fig = go.Figure()
        fig.add_annotation(text="No major risk drivers identified.", showarrow=False, font=dict(size=13))
        return style_plotly(fig, height=220)

    items = items[::-1]
    labels = [it["reason"] for it in items]
    vals = [float(it["shap_value"]) for it in items]
    colors = [COLOR_HIGH if v > 0 else COLOR_LOW for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP log-odds impact: %{x:+.4f}<extra></extra>",
        )
    )
    low_x = min(0.0, min(vals))
    high_x = max(0.0, max(vals))
    span = max(0.3, high_x - low_x)
    fig.add_vline(x=0, line_color=COLOR_SLATE, line_width=1.3)
    fig.update_layout(
        title="Key Risk & Protective Factors (SHAP)",
        xaxis_title="SHAP impact (red = risk, green = protective)",
        xaxis_range=[low_x - 0.30 * span, high_x + 0.38 * span],
        yaxis_title="",
    )
    return style_plotly(fig, height=270)


def page_executive_overview(df_plan: pd.DataFrame, metrics: dict[str, Any]) -> None:
    st.title("Executive Overview")
    st.caption("IBM Telco Customer Churn dataset (7,043 accounts) scored with tuned XGBoost pipeline.")

    total_customers = len(df_plan)
    actual_churn_rate = df_plan[TARGET_COL].mean()
    high_risk_count = int((df_plan["risk_tier"] == "High").sum())
    monthly_rev_at_risk = float(df_plan["revenue_at_risk"].sum()) / 12.0
    annual_net_saved = float(df_plan["estimated_revenue_saved"].sum())
    total_mrr = float(df_plan["MonthlyCharges"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("Total Customers", f"{total_customers:,}", f"Total MRR: ${total_mrr:,.0f}")
    with c2:
        render_kpi(
            "Historical Churn Rate",
            f"{actual_churn_rate:.1%}",
            f"{int(df_plan[TARGET_COL].sum()):,} churned accounts",
            accent=COLOR_HIGH,
        )
    with c3:
        render_kpi(
            "High-Risk Customers",
            f"{high_risk_count:,}",
            f"{high_risk_count / total_customers:.1%} of customer base (≥60% prob)",
            accent=COLOR_HIGH,
        )
    with c4:
        render_kpi(
            "Monthly Rev at Risk",
            f"${monthly_rev_at_risk:,.0f}",
            f"Annualized: ${monthly_rev_at_risk * 12:,.0f}",
            accent=COLOR_MED,
        )
    with c5:
        render_kpi(
            "Est. Annual Rev Saved",
            f"${annual_net_saved:,.0f}",
            "Default 25% save rate, 5% disc., $15 offer",
            accent=COLOR_LOW,
        )

    st.markdown(
        """<div class="section-note">
        <strong>Reading the dollars:</strong> Because the winning XGBoost model uses <code>scale_pos_weight = 2.77</code>
        to prioritize catching churners, raw predicted probabilities are shifted upward versus historical churn rates
        (e.g., High tier averages 77% predicted vs. 58% actual). Treat <strong>Revenue at Risk</strong> as a conservative
        risk-weighted upper bound. Adjust assumptions live in the <strong>Retention Simulator</strong> tab.
        </div>""",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([1.0, 1.35])
    with col_a:
        tier_df = (
            df_plan.groupby("risk_tier")
            .agg(
                customers=(ID_COL, "count"),
                rev_at_risk=("revenue_at_risk", "sum"),
                actual_rate=(TARGET_COL, "mean"),
            )
            .reindex(TIER_ORDER)
            .reset_index()
        )
        fig_tier = go.Figure(
            go.Bar(
                x=tier_df["risk_tier"],
                y=tier_df["customers"],
                marker_color=[TIER_COLORS[t] for t in tier_df["risk_tier"]],
                text=[
                    f"{int(n):,}<br>({r*100:.0f}% actual churn)"
                    for n, r in zip(tier_df["customers"], tier_df["actual_rate"])
                ],
                textposition="outside",
                customdata=tier_df["rev_at_risk"],
                hovertemplate="<b>%{x} Risk</b><br>Customers: %{y:,}<br>Annual Rev at Risk: $%{customdata:,.0f}<extra></extra>",
            )
        )
        fig_tier.update_layout(
            title="Customer Distribution by Risk Tier",
            yaxis_title="Customers",
            yaxis_range=[0, tier_df["customers"].max() * 1.25],
        )
        st.plotly_chart(style_plotly(fig_tier, height=340), width="stretch")

    with col_b:
        st.plotly_chart(
            make_segment_churn_chart(
                df_plan,
                "tenure_bucket",
                "Churn Rate by Tenure Bucket",
                order=["0-12 mo", "13-24 mo", "25-36 mo", "37-48 mo", "49-60 mo", "61-72 mo"],
            ),
            width="stretch",
        )

    r1, r2, r3 = st.columns(3)
    with r1:
        st.plotly_chart(
            make_segment_churn_chart(
                df_plan,
                "Contract",
                "Churn Rate by Contract Type",
                order=["Month-to-month", "One year", "Two year"],
            ),
            width="stretch",
        )
    with r2:
        st.plotly_chart(
            make_segment_churn_chart(
                df_plan,
                "InternetService",
                "Churn Rate by Internet Service",
                order=["Fiber optic", "DSL", "No"],
            ),
            width="stretch",
        )
    with r3:
        st.plotly_chart(
            make_segment_churn_chart(df_plan, "PaymentMethod", "Churn Rate by Payment Method"),
            width="stretch",
        )

    # Secondary row: Revenue at risk by recommended primary action
    act_df = (
        df_plan[df_plan["targeted"] == 1]
        .groupby("primary_action_category")
        .agg(customers=(ID_COL, "count"), rev_at_risk=("revenue_at_risk", "sum"), net_saved=("estimated_revenue_saved", "sum"))
        .sort_values("rev_at_risk", ascending=True)
        .reset_index()
    )
    fig_act = go.Figure(
        go.Bar(
            x=act_df["rev_at_risk"],
            y=act_df["primary_action_category"],
            orientation="h",
            marker_color=COLOR_BLUE,
            text=[f"${v:,.0f} ({int(n):,} accts)" for v, n in zip(act_df["rev_at_risk"], act_df["customers"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Annual Rev at Risk: $%{x:,.0f}<extra></extra>",
        )
    )
    fig_act.update_layout(
        title="Targeted Annual Revenue at Risk by Primary Retention Play",
        xaxis_title="Annual Revenue at Risk (USD)",
        xaxis_range=[0, act_df["rev_at_risk"].max() * 1.28],
        yaxis_title="",
    )
    st.plotly_chart(style_plotly(fig_act, height=340), width="stretch")


def page_high_risk_customers(df_plan: pd.DataFrame) -> None:
    st.title("High-Risk Customers & Action Queue")
    st.caption("Filter, sort, export to CSV, and inspect top 3 SHAP risk reasons plus recommended actions per customer.")

    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        tiers = st.multiselect("Risk Tier", TIER_ORDER, default=["High"])
    with f2:
        contracts = st.multiselect(
            "Contract", sorted(df_plan["Contract"].unique()), default=sorted(df_plan["Contract"].unique())
        )
    with f3:
        internet = st.multiselect(
            "Internet Service",
            sorted(df_plan["InternetService"].unique()),
            default=sorted(df_plan["InternetService"].unique()),
        )
    with f4:
        payments = st.multiselect(
            "Payment Method",
            sorted(df_plan["PaymentMethod"].unique()),
            default=sorted(df_plan["PaymentMethod"].unique()),
        )
    with f5:
        tenure_range = st.slider(
            "Tenure (months)",
            int(df_plan["tenure"].min()),
            int(df_plan["tenure"].max()),
            (int(df_plan["tenure"].min()), int(df_plan["tenure"].max())),
        )

    mask = (
        df_plan["risk_tier"].isin(tiers)
        & df_plan["Contract"].isin(contracts)
        & df_plan["InternetService"].isin(internet)
        & df_plan["PaymentMethod"].isin(payments)
        & df_plan["tenure"].between(tenure_range[0], tenure_range[1])
    )
    filtered = df_plan.loc[mask].copy()

    s1, s2, s3 = st.columns([1.4, 1.0, 1.0])
    with s1:
        sort_col = st.selectbox(
            "Sort by",
            ["revenue_at_risk", "churn_probability", "estimated_revenue_saved", "MonthlyCharges", "tenure"],
            index=0,
        )
    with s2:
        sort_asc = st.checkbox("Sort ascending", value=False)
    with s3:
        search_id = st.text_input("Search Customer ID", value="").strip()

    if search_id:
        filtered = filtered[filtered[ID_COL].str.contains(search_id, case=False, na=False)]

    filtered = filtered.sort_values(sort_col, ascending=sort_asc).reset_index(drop=True)

    # Summary strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Matching Customers", f"{len(filtered):,}", f"of {len(df_plan):,} total")
    with k2:
        render_kpi("Avg Churn Prob", f"{filtered['churn_probability'].mean():.1%}" if len(filtered) else "—", "")
    with k3:
        render_kpi("Filtered Rev at Risk", f"${filtered['revenue_at_risk'].sum():,.0f}", "Annualized", accent=COLOR_MED)
    with k4:
        render_kpi("Est. Net Rev Saved", f"${filtered['estimated_revenue_saved'].sum():,.0f}", "Under default assumptions", accent=COLOR_LOW)

    display_cols = [
        ID_COL,
        "risk_tier",
        "churn_probability",
        "Contract",
        "tenure",
        "InternetService",
        "PaymentMethod",
        "MonthlyCharges",
        "revenue_at_risk",
        "estimated_revenue_saved",
        "primary_action",
    ]
    st.download_button(
        label=f"⬇️ Download Filtered Table as CSV ({len(filtered):,} rows)",
        data=filtered[display_cols + ["top_reason_1", "top_reason_2", "top_reason_3", "all_recommended_actions"]]
        .to_csv(index=False)
        .encode("utf-8"),
        file_name="filtered_retention_queue.csv",
        mime="text/csv",
    )

    if filtered.empty:
        st.warning("No customers match the current filters. Widen the criteria above.")
        return

    st.dataframe(
        filtered[display_cols].head(500),
        width="stretch",
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn Prob", format="%.1%%", min_value=0.0, max_value=1.0
            ),
            "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
            "revenue_at_risk": st.column_config.NumberColumn("Rev at Risk ($/yr)", format="$%.0f"),
            "estimated_revenue_saved": st.column_config.NumberColumn("Est. Saved ($/yr)", format="$%.0f"),
        },
    )
    if len(filtered) > 500:
        st.caption(f"Showing top 500 of {len(filtered):,} rows. Use the CSV download button for the full list.")

    # Customer Detail Panel
    st.divider()
    st.subheader("Customer Detail Panel")
    selected_id = st.selectbox("Select a Customer ID to inspect", filtered[ID_COL].head(500).tolist())
    row = filtered.loc[filtered[ID_COL] == selected_id].iloc[0]

    left, mid, right = st.columns([0.95, 1.35, 1.15])
    with left:
        st.markdown(f"**Customer ID:** `{row[ID_COL]}` &nbsp; {risk_badge_html(str(row['risk_tier']))}", unsafe_allow_html=True)
        st.plotly_chart(
            make_probability_gauge(
                float(row["churn_probability"]), DEFAULT_HIGH_THRESHOLD, DEFAULT_MEDIUM_THRESHOLD
            ),
            width="stretch",
        )
        st.markdown(
            f"- **Contract:** {row['Contract']}\n"
            f"- **Tenure:** {int(row['tenure'])} months\n"
            f"- **Internet:** {row['InternetService']}\n"
            f"- **Payment:** {row['PaymentMethod']}\n"
            f"- **Monthly Bill:** ${row['MonthlyCharges']:.2f}\n"
            f"- **Annual Rev at Risk:** ${row['revenue_at_risk']:,.2f}\n"
            f"- **Est. Net Saved:** ${row['estimated_revenue_saved']:,.2f}\n"
            f"- **Historical Outcome:** {'Churned' if int(row[TARGET_COL]) == 1 else 'Retained'}"
        )

    with mid:
        reasons = []
        for idx in (1, 2, 3):
            r_text = row.get(f"top_reason_{idx}", "")
            r_val = row.get(f"top_reason_{idx}_shap", 0.0)
            if pd.notna(r_text) and str(r_text).strip():
                reasons.append({"reason": str(r_text), "shap_value": float(r_val)})
        pf_text = row.get("protective_factor", "")
        pf_val = row.get("protective_factor_shap", 0.0)
        protective = (
            {"reason": str(pf_text), "shap_value": float(pf_val)}
            if pd.notna(pf_text) and str(pf_text).strip()
            else None
        )
        st.plotly_chart(make_customer_shap_chart(reasons, protective), width="stretch")

    with right:
        st.markdown("#### Recommended Retention Actions")
        st.success(f"**Primary Play ({row['primary_action_category']}):**\n\n{row['primary_action']}")
        all_actions = [a.strip() for a in str(row["all_recommended_actions"]).split("|") if a.strip()]
        if len(all_actions) > 1:
            st.markdown("**Additional triggered actions:**")
            for act in all_actions[1:]:
                st.markdown(f"- {act}")
        st.markdown("#### Top 3 Risk Reasons")
        for i, r in enumerate(reasons, 1):
            st.markdown(f"{i}. **{r['reason']}** (`{r['shap_value']:+.3f}` SHAP)")


def page_churn_drivers(metrics: dict[str, Any]) -> None:
    st.title("Churn Drivers & Model Explainability")
    st.caption("Global SHAP values and XGBoost built-in Gain importance on the winning model.")

    shap_df = pd.DataFrame(metrics["top_shap_features"]).iloc[::-1]
    gain_df = pd.DataFrame(metrics["top_xgb_gain_features"]).iloc[::-1]

    c1, c2 = st.columns(2)
    with c1:
        fig_s = go.Figure(
            go.Bar(
                x=shap_df["mean_abs_shap"],
                y=shap_df["feature"],
                orientation="h",
                marker_color=COLOR_BLUE,
                text=[f"{v:.3f}" for v in shap_df["mean_abs_shap"]],
                textposition="outside",
            )
        )
        fig_s.update_layout(
            title="Top 15 Features — Global SHAP (Mean |SHAP|)",
            xaxis_title="Mean |SHAP value| (log-odds impact)",
            xaxis_range=[0, shap_df["mean_abs_shap"].max() * 1.22],
        )
        st.plotly_chart(style_plotly(fig_s, height=480), width="stretch")

    with c2:
        fig_g = go.Figure(
            go.Bar(
                x=gain_df["share_pct"],
                y=gain_df["feature"],
                orientation="h",
                marker_color=COLOR_MED,
                text=[f"{v:.1f}%" for v in gain_df["share_pct"]],
                textposition="outside",
            )
        )
        fig_g.update_layout(
            title="Top 15 Features — XGBoost Native Gain Share (%)",
            xaxis_title="Share of Total Split Gain (%)",
            xaxis_range=[0, gain_df["share_pct"].max() * 1.22],
        )
        st.plotly_chart(style_plotly(fig_g, height=480), width="stretch")

    col_img, col_txt = st.columns([1.25, 1.0])
    with col_img:
        beeswarm_path = FIGURES_DIR / "12_shap_summary.png"
        if beeswarm_path.exists():
            st.image(str(beeswarm_path), caption="SHAP Beeswarm Summary (Held-Out Test Set: red = higher feature value, right = higher churn risk)")
    with col_txt:
        st.subheader("Plain-English Business Takeaways")
        st.markdown(
            """
            1. **No contract lock-in is the #1 churn driver.** Month-to-month contracts account for **26.7%** of model gain (`0.526` mean |SHAP|), while **2-year contracts** are the strongest protective anchor.
            2. **First-year accounts are fragile.** Tenure (`0.403` |SHAP|) and the `0–12 mo` cohort (`6.1%` gain) show churn peaks early before customer habits settle in.
            3. **Fiber optic internet carries elevated risk.** Fiber accounts churn far more than DSL or no-internet subscribers (`6.3%` gain, `0.300` |SHAP|), flagging potential price/value or competitive friction.
            4. **Electronic check signals payment friction.** Manual e-check payers leave roughly 3× faster than automatic bank/card payers (`5.8%` gain, `0.178` |SHAP|).
            5. **Higher monthly bills push exit.** `MonthlyCharges` (`0.141`) and engineered `avg_monthly_charge_tenure` (`0.088`) reinforce churn when customers perceive low value relative to spend.
            6. **Security & support add-ons retain customers.** `OnlineSecurity` and `TechSupport` create measurable stickiness, far outperforming standalone streaming bundles.
            """
        )


def page_retention_simulator() -> None:
    st.title("Retention Strategy Simulator")
    st.caption("Adjust assumptions live to stress-test targeting thresholds, offer economics, and ROI.")

    with st.expander("Simulation Controls", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            success_rate_pct = st.slider("Retention success rate (%)", 5, 60, int(DEFAULT_RETENTION_SUCCESS_RATE * 100), 1)
            target_tiers = st.multiselect("Target risk tiers", TIER_ORDER, default=list(DEFAULT_TARGET_TIERS))
        with c2:
            discount_pct_val = st.slider("Offer discount (% of rev at risk)", 0, 25, int(DEFAULT_DISCOUNT_PCT * 100), 1)
            offer_cost = st.slider("Flat outreach/offer cost ($/customer)", 0, 100, int(DEFAULT_OFFER_COST_USD), 5)
        with c3:
            high_thr = st.slider("High-risk threshold", 0.45, 0.90, DEFAULT_HIGH_THRESHOLD, 0.05)
            med_thr = st.slider("Medium-risk threshold", 0.10, min(0.60, high_thr - 0.05), min(DEFAULT_MEDIUM_THRESHOLD, high_thr - 0.05), 0.05)

    sim_df = recompute_plan(
        high_threshold=high_thr,
        medium_threshold=med_thr,
        retention_success_rate=success_rate_pct / 100.0,
        discount_pct=discount_pct_val / 100.0,
        offer_cost_usd=float(offer_cost),
        target_tiers=tuple(target_tiers) if target_tiers else ("High",),
    )
    if not target_tiers:
        sim_df["targeted"] = 0
        sim_df["gross_revenue_saved"] = 0.0
        sim_df["estimated_offer_cost"] = 0.0
        sim_df["estimated_revenue_saved"] = 0.0

    summary = summarize_retention_plan(sim_df)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Targeted Customers", f"{summary['targeted_customers']:,}", f"of {summary['total_customers']:,}")
    with k2:
        render_kpi("Total Rev at Risk", f"${summary['total_revenue_at_risk']:,.0f}", "All accounts (annual)", accent=COLOR_MED)
    with k3:
        render_kpi("Gross Rev Saved", f"${summary['total_gross_saved']:,.0f}", f"At {success_rate_pct}% save rate", accent=COLOR_BLUE)
    with k4:
        render_kpi("Est. Program Cost", f"${summary['total_offer_cost']:,.0f}", f"{discount_pct_val}% disc. + ${offer_cost}/acct", accent=COLOR_HIGH)
    with k5:
        roi_color = COLOR_LOW if summary["total_net_saved"] >= 0 else COLOR_HIGH
        render_kpi(
            "Est. Net Rev Saved",
            f"${summary['total_net_saved']:,.0f}",
            f"ROI: {summary['roi_pct']:.1f}%",
            accent=roi_color,
        )

    left, right = st.columns(2)
    with left:
        t_sum = summary["tier_summary"].reset_index()
        fig_t = go.Figure()
        fig_t.add_trace(go.Bar(name="Revenue at Risk", x=t_sum["risk_tier"], y=t_sum["revenue_at_risk"], marker_color=COLOR_MED))
        fig_t.add_trace(go.Bar(name="Offer Cost", x=t_sum["risk_tier"], y=t_sum["estimated_offer_cost"], marker_color=COLOR_HIGH))
        fig_t.add_trace(go.Bar(name="Net Rev Saved", x=t_sum["risk_tier"], y=t_sum["estimated_revenue_saved"], marker_color=COLOR_LOW))
        fig_t.update_layout(
            barmode="group",
            title="Annual Economics by Risk Tier",
            yaxis_title="USD",
        )
        st.plotly_chart(style_plotly(fig_t, height=370), width="stretch")

    with right:
        rates = np.arange(0.05, 0.56, 0.02)
        targeted_rar = float(sim_df.loc[sim_df["targeted"] == 1, "revenue_at_risk"].sum())
        cost_total = summary["total_offer_cost"]
        net_curve = targeted_rar * rates - cost_total
        fig_sens = go.Figure()
        fig_sens.add_trace(
            go.Scatter(
                x=rates * 100,
                y=net_curve,
                mode="lines+markers",
                line=dict(color=COLOR_BLUE, width=2.5),
                marker=dict(size=5),
                name="Net Revenue Saved",
                hovertemplate="Save rate: %{x:.0f}%<br>Net saved: $%{y:,.0f}<extra></extra>",
            )
        )
        fig_sens.add_hline(y=0, line_dash="dash", line_color=COLOR_HIGH, annotation_text="Break-even")
        fig_sens.add_vline(x=success_rate_pct, line_dash="dot", line_color="#0F172A", annotation_text=f"Selected ({success_rate_pct}%)")
        fig_sens.update_layout(
            title="Sensitivity: Net Revenue Saved vs. Retention Success Rate",
            xaxis_title="Retention Success Rate (%)",
            yaxis_title="Estimated Net Annual Value (USD)",
        )
        st.plotly_chart(style_plotly(fig_sens, height=370), width="stretch")

    st.subheader("Breakdown by Risk Tier")
    disp_tier = summary["tier_summary"].copy()
    disp_tier["actual_churn_rate"] = (disp_tier["actual_churn_rate"] * 100).round(1)
    disp_tier["avg_churn_prob"] = (disp_tier["avg_churn_prob"] * 100).round(1)
    st.dataframe(
        disp_tier.reset_index(),
        width="stretch",
        hide_index=True,
        column_config={
            "actual_churn_rate": st.column_config.NumberColumn("Actual Churn (%)", format="%.1f%%"),
            "avg_churn_prob": st.column_config.NumberColumn("Avg Pred Prob (%)", format="%.1f%%"),
            "revenue_at_risk": st.column_config.NumberColumn("Rev at Risk ($)", format="$%.0f"),
            "gross_revenue_saved": st.column_config.NumberColumn("Gross Saved ($)", format="$%.0f"),
            "estimated_offer_cost": st.column_config.NumberColumn("Offer Cost ($)", format="$%.0f"),
            "estimated_revenue_saved": st.column_config.NumberColumn("Net Saved ($)", format="$%.0f"),
        },
    )


def page_model_performance(metrics: dict[str, Any], test_df: pd.DataFrame) -> None:
    st.title("Model Performance & Evaluation")
    st.caption(f"Stratified 80/20 split ({metrics['split']['train_rows']:,} train / {metrics['split']['test_rows']:,} test, 5-fold CV RandomizedSearchCV).")

    sel = metrics["selected_model"]
    rows = []
    for name, res in metrics["models"].items():
        d, t = res["test_default"], res["test_tuned"]
        rows.append(
            {
                "Model": f"⭐ {name}" if name == sel["name"] else name,
                "CV ROC-AUC": f"{res['cv_roc_auc']:.4f} ± {res['cv_roc_auc_std']:.4f}",
                "Test ROC-AUC": d["roc_auc"],
                "Test PR-AUC": d["pr_auc"],
                "Acc (0.50)": d["accuracy"],
                "Prec (0.50)": d["precision"],
                "Rec (0.50)": d["recall"],
                "F1 (0.50)": d["f1"],
                "OOF Thr": res["chosen_threshold"],
                "Prec (Tuned)": t["precision"],
                "Rec (Tuned)": t["recall"],
                "F1 (Tuned)": t["f1"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown(
        f"""<div class="section-note">
        <strong>Why {sel['name']} was chosen:</strong> {sel['justification']}<br>
        <strong>SMOTE CV ablation:</strong> Applying SMOTE strictly inside CV folds scored
        ROC-AUC <code>{metrics['smote_cv_ablation_xgboost']['cv_roc_auc']:.4f}</code> vs.
        <code>{metrics['models']['XGBoost']['cv_roc_auc']:.4f}</code> with native <code>scale_pos_weight</code>,
        so class weighting was retained.
        </div>""",
        unsafe_allow_html=True,
    )

    y_true = test_df["actual_churn"].astype(int).values
    y_proba = test_df["churn_probability"].astype(float).values

    st.subheader("Interactive Winning-Model Threshold Explorer (Held-Out Test Set)")
    thr = st.slider(
        "Decision threshold for classifying a customer as likely to churn",
        0.15,
        0.85,
        float(sel["decision_threshold"]),
        0.01,
    )
    y_pred = (y_proba >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi("Accuracy", f"{accuracy_score(y_true, y_pred):.1%}")
    with m2:
        render_kpi("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.1%}", accent=COLOR_BLUE)
    with m3:
        render_kpi("Recall (Churners)", f"{recall_score(y_true, y_pred, zero_division=0):.1%}", f"{tp}/{tp+fn} caught", accent=COLOR_HIGH)
    with m4:
        render_kpi("F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.3f}", accent=COLOR_LOW)
    with m5:
        render_kpi("ROC-AUC / PR-AUC", f"{roc_auc_score(y_true, y_proba):.3f}", f"PR-AUC: {average_precision_score(y_true, y_proba):.3f}")

    c1, c2, c3 = st.columns(3)
    with c1:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"XGBoost (AUC={roc_auc_score(y_true, y_proba):.3f})", line=dict(color=COLOR_HIGH, width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#94A3B8", dash="dash")))
        # Current threshold operating point
        cur_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        cur_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fig_roc.add_trace(go.Scatter(x=[cur_fpr], y=[cur_tpr], mode="markers", name=f"thr={thr:.2f}", marker=dict(color="#0F172A", size=10, symbol="diamond")))
        fig_roc.update_layout(title="ROC Curve (XGBoost)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(style_plotly(fig_roc, height=360), width="stretch")

    with c2:
        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"XGBoost (PR-AUC={average_precision_score(y_true, y_proba):.3f})", line=dict(color=COLOR_BLUE, width=2.5)))
        fig_pr.add_hline(y=float(y_true.mean()), line_dash="dash", line_color="#94A3B8", annotation_text=f"Baseline {y_true.mean():.2f}")
        cur_prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        fig_pr.add_trace(go.Scatter(x=[cur_tpr], y=[cur_prec], mode="markers", name=f"thr={thr:.2f}", marker=dict(color="#0F172A", size=10, symbol="diamond")))
        fig_pr.update_layout(title="Precision-Recall Curve (XGBoost)", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(style_plotly(fig_pr, height=360), width="stretch")

    with c3:
        z = np.array([[tn, fp], [fn, tp]])
        text_labels = np.array([[f"TN: {tn}<br>({tn/(tn+fp)*100:.1f}%)", f"FP: {fp}<br>({fp/(tn+fp)*100:.1f}%)"],
                                [f"FN: {fn}<br>({fn/(fn+tp)*100:.1f}%)", f"TP: {tp}<br>({tp/(fn+tp)*100:.1f}%)"]])
        fig_cm = go.Figure(
            go.Heatmap(
                z=z,
                x=["Pred: Stay", "Pred: Churn"],
                y=["Actual: Stay", "Actual: Churn"],
                text=text_labels,
                texttemplate="%{text}",
                textfont={"size": 13},
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(title=f"Confusion Matrix (thr={thr:.2f})", yaxis_autorange="reversed")
        st.plotly_chart(style_plotly(fig_cm, height=360), width="stretch")

    with st.expander("View Static 3-Model Comparison Charts"):
        col_a, col_b = st.columns(2)
        if (FIGURES_DIR / "09_roc_pr_curves.png").exists():
            col_a.image(str(FIGURES_DIR / "09_roc_pr_curves.png"))
        if (FIGURES_DIR / "10_confusion_matrices.png").exists():
            col_b.image(str(FIGURES_DIR / "10_confusion_matrices.png"))


def page_predict_customer(pipeline, explainer, feature_names: list[str]) -> None:
    st.title("Predict a Customer")
    st.caption("Enter customer attributes to generate a live churn probability, risk tier, SHAP explanation, and retention plan.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Account & Billing**")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=3, step=1)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=85.0, step=1.0)
            auto_total = st.checkbox("Auto-compute TotalCharges (tenure × monthly)", value=True)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=12000.0,
                value=float(tenure * monthly_charges),
                step=10.0,
                disabled=auto_total,
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with c2:
            st.markdown("**Core Services**")
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"])
            online_security = st.selectbox("Online Security", ["No", "Yes"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes"])

        with c3:
            st.markdown("**Streaming & Demographics**")
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        actual_total = float(tenure * monthly_charges) if auto_total else float(total_charges)
        # Normalize add-ons when no internet/phone service
        if internet_service == "No":
            online_security = tech_support = online_backup = device_protection = streaming_tv = streaming_movies = "No"
        if phone_service == "No":
            multiple_lines = "No"

        input_row = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": actual_total,
        }
        input_df = pd.DataFrame([input_row])

        prob = float(pipeline.predict_proba(input_df)[0, 1])
        tier = str(assign_risk_tier([prob], DEFAULT_HIGH_THRESHOLD, DEFAULT_MEDIUM_THRESHOLD).iloc[0])
        rev_at_risk = prob * float(monthly_charges) * 12.0

        # Live SHAP explanation
        X_eng = pipeline.named_steps["features"].transform(input_df)
        X_trans_arr = pipeline.named_steps["preprocess"].transform(X_eng)
        X_trans_df = pd.DataFrame(X_trans_arr, columns=feature_names)
        raw_shap = explainer.shap_values(X_trans_arr)
        shap_row = raw_shap[1][0] if isinstance(raw_shap, list) else raw_shap[0]
        exp = explain_single_customer(shap_row, X_eng.iloc[0], X_trans_df.iloc[0], feature_names, top_k=3)

        # Attach top reasons so retention rules boost aligned actions
        enriched_row = pd.Series(input_row)
        for i, r in enumerate(exp["top_risk_reasons"], 1):
            enriched_row[f"top_reason_{i}"] = r["reason"]
        rec = recommend_actions_for_row(enriched_row, DEFAULT_HIGH_CHARGE_THRESHOLD, risk_tier=tier)

        st.divider()
        r1, r2, r3 = st.columns([0.95, 1.35, 1.1])
        with r1:
            st.markdown(f"### Prediction Result &nbsp; {risk_badge_html(tier)}", unsafe_allow_html=True)
            st.plotly_chart(make_probability_gauge(prob, DEFAULT_HIGH_THRESHOLD, DEFAULT_MEDIUM_THRESHOLD), width="stretch")
            render_kpi("Est. Annual Rev at Risk", f"${rev_at_risk:,.2f}", f"Annual value: ${monthly_charges * 12:,.2f}", accent=TIER_COLORS[tier])

        with r2:
            st.plotly_chart(make_customer_shap_chart(exp["top_risk_reasons"], exp["top_protective_factor"]), width="stretch")

        with r3:
            st.markdown("#### Recommended Retention Plan")
            if tier == "High":
                st.error(f"**Primary Play ({rec['primary_action_category']}):**\n\n{rec['primary_action']}")
            elif tier == "Medium":
                st.warning(f"**Primary Play ({rec['primary_action_category']}):**\n\n{rec['primary_action']}")
            else:
                st.success(f"**Primary Play ({rec['primary_action_category']}):**\n\n{rec['primary_action']}")

            all_acts = [a.strip() for a in rec["all_recommended_actions"].split("|") if a.strip()]
            if len(all_acts) > 1:
                st.markdown("**Other applicable actions:**")
                for a in all_acts[1:]:
                    st.markdown(f"- {a}")


def main() -> None:
    pipeline, explainer, feature_names = load_pipeline_and_explainer()
    metrics = load_metrics()
    df_plan = load_retention_plan()
    test_df = load_test_predictions()

    st.sidebar.title("📊 Telco Churn & Retention")
    st.sidebar.caption("End-to-end ML & decision dashboard")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Executive Overview",
            "High-Risk Customers",
            "Churn Drivers",
            "Retention Simulator",
            "Model Performance",
            "Predict a Customer",
        ],
    )

    st.sidebar.divider()
    sel = metrics["selected_model"]
    st.sidebar.markdown(
        f"**Active Model:** `{sel['name']}`  \n"
        f"**Test ROC-AUC:** `{sel['test_metrics_default_0_50']['roc_auc']:.3f}`  \n"
        f"**Test PR-AUC:** `{sel['test_metrics_default_0_50']['pr_auc']:.3f}`  \n"
        f"**OOF Threshold:** `{sel['decision_threshold']:.2f}`  \n"
        f"**Test Recall (tuned):** `{sel['test_metrics_tuned']['recall']:.1%}`"
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Risk Tier Legend**  \n"
        "🔴 **High:** ≥ 60%  \n"
        "🟠 **Medium:** 30% – 60%  \n"
        "🟢 **Low:** < 30%"
    )

    if page == "Executive Overview":
        page_executive_overview(df_plan, metrics)
    elif page == "High-Risk Customers":
        page_high_risk_customers(df_plan)
    elif page == "Churn Drivers":
        page_churn_drivers(metrics)
    elif page == "Retention Simulator":
        page_retention_simulator()
    elif page == "Model Performance":
        page_model_performance(metrics, test_df)
    elif page == "Predict a Customer":
        page_predict_customer(pipeline, explainer, feature_names)


if __name__ == "__main__":
    main()
