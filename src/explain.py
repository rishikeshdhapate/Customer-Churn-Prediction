"""Global and per-customer SHAP + XGBoost explainability utilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import CLEAN_DATA_PATH, ID_COL, TARGET_COL, split_features_target
from src.features import get_clean_feature_names

PIPELINE_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
CUSTOMER_EXPLANATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "customer_shap_explanations.csv"

# Human-readable labels when a one-hot column equals 1 vs 0
ONEHOT_BUSINESS_LABELS: dict[str, tuple[str, str]] = {
    "Contract_Month-to-month": ("On a month-to-month contract", "Not on a month-to-month contract"),
    "Contract_One year": ("On a 1-year contract", "Not on a 1-year contract"),
    "Contract_Two year": ("On a 2-year contract", "No 2-year contract commitment"),
    "InternetService_Fiber optic": ("Has fiber optic internet", "Does not have fiber optic internet"),
    "InternetService_DSL": ("Has DSL internet", "Does not have DSL internet"),
    "InternetService_No": ("No internet service", "Subscribes to internet service"),
    "PaymentMethod_Electronic check": ("Pays by electronic check", "Does not pay by electronic check"),
    "PaymentMethod_Mailed check": ("Pays by mailed check", "Does not pay by mailed check"),
    "PaymentMethod_Bank transfer (automatic)": ("Uses automatic bank transfer", "No automatic bank transfer"),
    "PaymentMethod_Credit card (automatic)": ("Uses automatic credit card", "No automatic credit card"),
    "PaperlessBilling_Yes": ("Uses paperless billing", "Uses paper billing"),
    "PaperlessBilling_No": ("Uses paper billing", "Uses paperless billing"),
    "OnlineSecurity_No": ("No online security add-on", "Has online security add-on"),
    "OnlineSecurity_Yes": ("Has online security add-on", "No online security add-on"),
    "OnlineBackup_No": ("No online backup add-on", "Has online backup add-on"),
    "OnlineBackup_Yes": ("Has online backup add-on", "No online backup add-on"),
    "DeviceProtection_No": ("No device protection add-on", "Has device protection add-on"),
    "DeviceProtection_Yes": ("Has device protection add-on", "No device protection add-on"),
    "TechSupport_No": ("No tech support add-on", "Has tech support add-on"),
    "TechSupport_Yes": ("Has tech support add-on", "No tech support add-on"),
    "StreamingTV_Yes": ("Has streaming TV", "No streaming TV"),
    "StreamingTV_No": ("No streaming TV", "Has streaming TV"),
    "StreamingMovies_Yes": ("Has streaming movies", "No streaming movies"),
    "StreamingMovies_No": ("No streaming movies", "Has streaming movies"),
    "MultipleLines_Yes": ("Has multiple phone lines", "Single/no phone line"),
    "MultipleLines_No": ("Single/no phone line", "Has multiple phone lines"),
    "PhoneService_Yes": ("Has phone service", "No phone service"),
    "PhoneService_No": ("No phone service", "Has phone service"),
    "Partner_Yes": ("Has a partner", "No partner on account"),
    "Partner_No": ("No partner on account", "Has a partner"),
    "Dependents_Yes": ("Has dependents", "No dependents on account"),
    "Dependents_No": ("No dependents on account", "Has dependents"),
    "gender_Female": ("Female subscriber", "Male subscriber"),
    "gender_Male": ("Male subscriber", "Female subscriber"),
}


def compute_transformed_and_shap(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, float]:
    """Return engineered raw DF, transformed DF, SHAP matrix, and base value."""
    feat_step = pipeline.named_steps["features"]
    prep_step = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]

    X_eng = feat_step.transform(X)
    X_trans_arr = prep_step.transform(X_eng)
    feature_names = get_clean_feature_names(pipeline)
    X_trans = pd.DataFrame(X_trans_arr, columns=feature_names, index=X.index)

    explainer = shap.TreeExplainer(clf)
    raw_shap = explainer.shap_values(X_trans_arr)
    if isinstance(raw_shap, list):
        shap_vals = raw_shap[1]
        base_val = float(np.ravel(explainer.expected_value)[1])
    elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
        shap_vals = raw_shap[:, :, 1]
        base_val = float(np.ravel(explainer.expected_value)[1])
    else:
        shap_vals = raw_shap
        base_val = float(np.ravel(explainer.expected_value)[0])

    return X_eng, X_trans, shap_vals, base_val


def format_feature_reason(feature_name: str, eng_row: pd.Series, trans_val: float) -> str:
    """Translate a transformed feature + customer's actual value into plain English."""
    if feature_name in ONEHOT_BUSINESS_LABELS:
        label_one, label_zero = ONEHOT_BUSINESS_LABELS[feature_name]
        return label_one if trans_val >= 0.5 else label_zero

    if feature_name.startswith("tenure_group_"):
        grp = feature_name.replace("tenure_group_", "")
        return f"Tenure cohort: {grp}" if trans_val >= 0.5 else f"Outside tenure cohort {grp}"

    if feature_name == "tenure":
        months = int(eng_row["tenure"])
        unit = "month" if months == 1 else "months"
        return f"Tenure: {months} {unit}"
    if feature_name == "MonthlyCharges":
        return f"Monthly bill: ${eng_row['MonthlyCharges']:.2f}/mo"
    if feature_name == "TotalCharges":
        return f"Total billed: ${eng_row['TotalCharges']:,.2f}"
    if feature_name == "avg_monthly_charge_tenure":
        return f"Avg monthly spend: ${eng_row['avg_monthly_charge_tenure']:.2f}/mo"
    if feature_name == "num_addon_services":
        return f"Add-on services: {int(eng_row['num_addon_services'])} of 6"
    if feature_name == "SeniorCitizen":
        return "Senior citizen account" if int(eng_row["SeniorCitizen"]) == 1 else "Non-senior account"
    if feature_name == "has_streaming":
        return "Has streaming bundle" if int(eng_row["has_streaming"]) == 1 else "No streaming bundle"
    if feature_name == "is_auto_pay":
        return "Enrolled in auto-pay" if int(eng_row["is_auto_pay"]) == 1 else "Not enrolled in auto-pay"

    return feature_name.replace("_", " ")


def _canonical_group(feature_name: str) -> str:
    """Group redundant complementary one-hot columns so top-3 reasons never repeat the same concept."""
    for prefix in (
        "Contract_",
        "InternetService_",
        "PaymentMethod_",
        "PaperlessBilling_",
        "OnlineSecurity_",
        "OnlineBackup_",
        "DeviceProtection_",
        "TechSupport_",
        "StreamingTV_",
        "StreamingMovies_",
        "MultipleLines_",
        "PhoneService_",
        "Partner_",
        "Dependents_",
        "gender_",
        "tenure_group_",
    ):
        if feature_name.startswith(prefix):
            return prefix.rstrip("_")
    # Merge tenure & tenure_group only when duplicating? Keep separate unless exact same group.
    if feature_name == "tenure_group":
        return "tenure"
    return feature_name


def explain_single_customer(
    shap_row: np.ndarray,
    eng_row: pd.Series,
    trans_row: pd.Series,
    feature_names: list[str],
    top_k: int = 3,
    deduplicate_groups: bool = True,
) -> dict[str, Any]:
    """Return top `top_k` risk-increasing reasons and top protective factor for one customer."""
    order_risk = np.argsort(shap_row)[::-1]
    top_risk_reasons: list[dict[str, Any]] = []
    seen_groups: set[str] = set()

    for idx in order_risk:
        val = float(shap_row[idx])
        if val <= 0:
            break
        fname = feature_names[idx]
        group = _canonical_group(fname)
        # Avoid repeating e.g. both "OnlineSecurity_No" and "OnlineSecurity_Yes"
        # or "tenure" and "tenure_group_0-12 mo" as separate reasons
        if deduplicate_groups:
            if group in seen_groups:
                continue
            if group == "tenure_group" and "tenure" in seen_groups:
                continue
            if group == "tenure" and "tenure_group" in seen_groups:
                continue
            seen_groups.add(group)

        top_risk_reasons.append(
            {
                "feature": fname,
                "reason": format_feature_reason(fname, eng_row, float(trans_row.iloc[idx])),
                "shap_value": round(val, 4),
            }
        )
        if len(top_risk_reasons) >= top_k:
            break

    # Top protective factor (most negative SHAP value)
    min_idx = int(np.argmin(shap_row))
    top_protective = None
    if float(shap_row[min_idx]) < 0:
        pfname = feature_names[min_idx]
        top_protective = {
            "feature": pfname,
            "reason": format_feature_reason(pfname, eng_row, float(trans_row.iloc[min_idx])),
            "shap_value": round(float(shap_row[min_idx]), 4),
        }

    return {
        "top_risk_reasons": top_risk_reasons,
        "top_protective_factor": top_protective,
    }


def get_xgb_native_importance(pipeline: Pipeline, importance_type: str = "gain") -> pd.DataFrame:
    """Extract XGBoost built-in feature importance mapped to transformed feature names."""
    clf = pipeline.named_steps["clf"]
    feature_names = get_clean_feature_names(pipeline)
    booster = clf.get_booster()
    score_map = booster.get_score(importance_type=importance_type)

    rows = []
    for i, fname in enumerate(feature_names):
        key = f"f{i}"
        rows.append(
            {
                "feature": fname,
                f"importance_{importance_type}": float(score_map.get(key, 0.0)),
            }
        )
    out = pd.DataFrame(rows).sort_values(f"importance_{importance_type}", ascending=False)
    total = out[f"importance_{importance_type}"].sum()
    if total > 0:
        out["share_pct"] = out[f"importance_{importance_type}"] / total * 100
    else:
        out["share_pct"] = 0.0
    return out.reset_index(drop=True)


def plot_shap_bar(
    shap_vals: np.ndarray,
    feature_names: list[str],
    save_path: Path,
    top_n: int = 15,
) -> pd.DataFrame:
    """Save horizontal bar chart of mean absolute SHAP values (global impact)."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    df_imp = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    plot_df = df_imp.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    bars = ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#2B6CB0", height=0.68)
    ax.set_xlabel("Mean |SHAP value| (average impact on churn log-odds)")
    ax.set_title(f"Top {top_n} Churn Drivers — Global SHAP Importance", fontweight="bold", fontsize=13)
    ax.set_xlim(0, plot_df["mean_abs_shap"].max() * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3)

    for bar, val in zip(bars, plot_df["mean_abs_shap"]):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df_imp


def plot_xgb_importance_comparison(
    gain_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    save_path: Path,
    top_n: int = 15,
) -> None:
    """Plot XGBoost native gain importance side-by-side with global SHAP importance."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.0))

    g_plot = gain_df.head(top_n).iloc[::-1]
    bars_g = axes[0].barh(g_plot["feature"], g_plot["share_pct"], color="#C05621", height=0.68)
    axes[0].set_title(f"XGBoost Built-In Importance (Gain Share %)", fontweight="bold", fontsize=12)
    axes[0].set_xlabel("Share of Total Gain (%)")
    axes[0].set_xlim(0, g_plot["share_pct"].max() * 1.22)
    for bar, val in zip(bars_g, g_plot["share_pct"]):
        axes[0].text(val + 0.35, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")

    s_plot = shap_df.head(top_n).iloc[::-1]
    bars_s = axes[1].barh(s_plot["feature"], s_plot["mean_abs_shap"], color="#2B6CB0", height=0.68)
    axes[1].set_title(f"Global SHAP Importance (Mean |SHAP|)", fontweight="bold", fontsize=12)
    axes[1].set_xlabel("Mean |SHAP value| (log-odds impact)")
    axes[1].set_xlim(0, s_plot["mean_abs_shap"].max() * 1.22)
    for bar, val in zip(bars_s, s_plot["mean_abs_shap"]):
        axes[1].text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_customer_examples(
    sample_records: list[dict[str, Any]],
    save_path: Path,
) -> None:
    """Plot local SHAP explanations for 3 example high-risk customers."""
    n = len(sample_records)
    fig, axes = plt.subplots(1, n, figsize=(5.3 * n, 4.6))
    if n == 1:
        axes = [axes]

    for ax, rec in zip(axes, sample_records):
        items = list(rec["top_risk_reasons"])
        if rec["top_protective_factor"] is not None:
            items.append(rec["top_protective_factor"])
        # Reverse so strongest risk driver is on top
        items = items[::-1]
        labels = [it["reason"] for it in items]
        vals = [it["shap_value"] for it in items]
        colors = ["#D64545" if v > 0 else "#2F855A" for v in vals]

        bars = ax.barh(labels, vals, color=colors, height=0.55)
        ax.axvline(0, color="#4A5568", linewidth=1.1)
        ax.set_title(
            f"Customer {rec['customerID']}\nChurn Prob: {rec['churn_probability']:.1%} | Actual: {'Churn' if rec['actual_churn'] == 1 else 'Stay'}",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.set_xlabel("SHAP impact on churn log-odds")
        low_x = min(0.0, min(vals))
        high_x = max(vals)
        span = max(0.3, high_x - low_x)
        ax.set_xlim(low_x - 0.28 * span, high_x + 0.26 * span)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.3)

        for bar, val in zip(bars, vals):
            offset = 0.025 * span
            if val >= 0:
                ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"+{val:.2f}", va="center", ha="left", fontsize=8.5, fontweight="bold")
            else:
                ax.text(val - offset, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", ha="right", fontsize=8.5, fontweight="bold")

    fig.suptitle("Per-Customer SHAP Explanations (Red = Increases Risk, Green = Lowers Risk)", fontweight="bold", fontsize=13, y=1.04)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_explainability_report() -> dict[str, Any]:
    """Generate global & per-customer SHAP artifacts and update models/metrics.json."""
    pipeline = joblib.load(PIPELINE_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    df_clean = pd.read_csv(CLEAN_DATA_PATH)
    X_all, y_all, customer_ids = split_features_target(df_clean)

    # 1. Global SHAP on full dataset? Better: compute on ALL 7,043 rows so every customer has
    #    exact top-3 SHAP reasons ready for Step 5 dashboard lookup!
    probas_all = pipeline.predict_proba(X_all)[:, 1]
    X_eng, X_trans, shap_vals, base_val = compute_transformed_and_shap(pipeline, X_all)
    feature_names = list(X_trans.columns)

    # Note: keep global summary consistent using the held-out test set for evaluation visuals
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_predictions.csv")
    test_ids = set(test_df[ID_COL])
    test_mask = customer_ids.isin(test_ids).values

    # Global SHAP summary beeswarm (re-verify/keep on test set)
    plt.figure(figsize=(10.2, 6.2))
    shap.summary_plot(shap_vals[test_mask], X_trans.loc[test_mask], max_display=15, show=False)
    plt.title("Global SHAP Feature Impact (Positive = Higher Churn Risk)", fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "12_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Global SHAP bar plot & XGBoost native gain comparison
    shap_imp_df = plot_shap_bar(
        shap_vals[test_mask], feature_names, FIGURES_DIR / "13_shap_bar_importance.png", top_n=15
    )
    gain_imp_df = get_xgb_native_importance(pipeline, importance_type="gain")
    plot_xgb_importance_comparison(
        gain_imp_df, shap_imp_df, FIGURES_DIR / "14_xgb_feature_importance.png", top_n=15
    )

    # 2. Per-customer top-3 reasons for all 7,043 customers
    threshold = float(metrics["selected_model"]["decision_threshold"])
    records = []
    for i in range(len(df_clean)):
        exp = explain_single_customer(
            shap_vals[i],
            X_eng.iloc[i],
            X_trans.iloc[i],
            feature_names,
            top_k=3,
            deduplicate_groups=True,
        )
        reasons = exp["top_risk_reasons"]
        pf = exp["top_protective_factor"]
        records.append(
            {
                ID_COL: customer_ids.iloc[i],
                "actual_churn": int(y_all.iloc[i]),
                "churn_probability": round(float(probas_all[i]), 6),
                "flagged_high_risk": int(probas_all[i] >= threshold),
                "top_reason_1": reasons[0]["reason"] if len(reasons) > 0 else "",
                "top_reason_1_shap": reasons[0]["shap_value"] if len(reasons) > 0 else 0.0,
                "top_reason_2": reasons[1]["reason"] if len(reasons) > 1 else "",
                "top_reason_2_shap": reasons[1]["shap_value"] if len(reasons) > 1 else 0.0,
                "top_reason_3": reasons[2]["reason"] if len(reasons) > 2 else "",
                "top_reason_3_shap": reasons[2]["shap_value"] if len(reasons) > 2 else 0.0,
                "protective_factor": pf["reason"] if pf else "",
                "protective_factor_shap": pf["shap_value"] if pf else 0.0,
            }
        )

    exp_df = pd.DataFrame(records)
    CUSTOMER_EXPLANATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    exp_df.to_csv(CUSTOMER_EXPLANATIONS_PATH, index=False)

    # Pick 3 illustrative high-risk test-set customers spanning different profiles:
    # (1) very high risk new month-to-month fiber customer, (2) mid-tenure high bill, (3) senior electronic check
    test_indices = np.where(test_mask)[0]
    test_scored = sorted(
        [(idx, float(probas_all[idx])) for idx in test_indices],
        key=lambda t: t[1],
        reverse=True,
    )
    chosen_idxs = [test_scored[0][0]]
    # Pick a distinct risk profile around rank ~50 and ~150
    for rank_guess in (60, 180):
        idx_cand = test_scored[min(rank_guess, len(test_scored) - 1)][0]
        if idx_cand not in chosen_idxs:
            chosen_idxs.append(idx_cand)

    sample_records = []
    for idx in chosen_idxs:
        exp = explain_single_customer(
            shap_vals[idx], X_eng.iloc[idx], X_trans.iloc[idx], feature_names, top_k=3
        )
        sample_records.append(
            {
                "customerID": str(customer_ids.iloc[idx]),
                "actual_churn": int(y_all.iloc[idx]),
                "churn_probability": round(float(probas_all[idx]), 4),
                **exp,
            }
        )
    plot_customer_examples(sample_records, FIGURES_DIR / "15_customer_shap_examples.png")

    # 3. Update metrics.json with XGBoost gain importance + SHAP global ranking + sample explanations
    metrics["top_shap_features"] = [
        {"feature": r["feature"], "mean_abs_shap": round(float(r["mean_abs_shap"]), 4)}
        for _, r in shap_imp_df.head(15).iterrows()
    ]
    metrics["top_xgb_gain_features"] = [
        {
            "feature": r["feature"],
            "gain": round(float(r["importance_gain"]), 4),
            "share_pct": round(float(r["share_pct"]), 2),
        }
        for _, r in gain_imp_df.head(15).iterrows()
    ]
    metrics["shap_base_value_log_odds"] = round(base_val, 4)
    metrics["sample_customer_explanations"] = sample_records
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "base_value": base_val,
        "explanations_rows": len(exp_df),
        "top_shap_10": metrics["top_shap_features"][:10],
        "top_gain_10": metrics["top_xgb_gain_features"][:10],
        "sample_records": sample_records,
    }


if __name__ == "__main__":
    summary = run_explainability_report()
    print(f"Saved per-customer explanations ({summary['explanations_rows']} rows) to {CUSTOMER_EXPLANATIONS_PATH}")
    print(f"SHAP base value (log-odds): {summary['base_value']:.4f}")
    print("\nTop 10 Global SHAP features:")
    for item in summary["top_shap_10"]:
        print(f"  {item['feature']:38s} {item['mean_abs_shap']:.4f}")
    print("\nTop 10 XGBoost Gain features:")
    for item in summary["top_gain_10"]:
        print(f"  {item['feature']:38s} {item['share_pct']:.2f}%")
    print("\nSample per-customer explanations:")
    for rec in summary["sample_records"]:
        print(f"  Customer {rec['customerID']} (prob={rec['churn_probability']:.1%}, actual={rec['actual_churn']}):")
        for i, r in enumerate(rec["top_risk_reasons"], 1):
            print(f"    {i}. {r['reason']} (+{r['shap_value']:.3f})")
        if rec["top_protective_factor"]:
            pf = rec["top_protective_factor"]
            print(f"    Protective: {pf['reason']} ({pf['shap_value']:.3f})")
