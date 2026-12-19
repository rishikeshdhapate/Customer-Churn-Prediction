# Customer Churn Prediction & Retention Dashboard — Complete Step-by-Step Guide

This document explains the entire **Customer Churn Prediction & Retention Dashboard** project from start to finish: why each decision was made, how data flows through every module, what each file does, and how to reproduce or extend the system.

---

## Project Architecture Overview

```text
WA_Fn-UseC_-Telco-Customer-Churn.csv (7,043 rows × 21 cols)
   │
   ▼  Step 1: src/data_prep.py + notebooks/01_eda.ipynb
telco_churn_clean.csv (7,043 rows × 21 cols, 0 nulls) + 8 EDA charts
   │
   ▼  Step 2 & 3: src/features.py + src/train.py + src/evaluate.py + notebooks/02_modeling.ipynb
models/churn_pipeline.joblib (TelcoFeatureEngineer -> ColumnTransformer -> XGBoost)
models/metrics.json + test_predictions.csv + 4 evaluation/SHAP charts
   │
   ▼  Step 4: src/explain.py
customer_shap_explanations.csv (top 3 risk reasons + protective factor per customer)
   │
   ▼  Step 5: src/retention.py
retention_plan.csv (risk tiers, rule-based actions, revenue at risk, ROI)
   │
   ▼  Step 6: app/streamlit_app.py
6-page interactive Streamlit + Plotly decision dashboard
```

---

## Step 1: Data Cleaning & Exploratory Data Analysis (`src/data_prep.py`, `notebooks/01_eda.ipynb`)

### Problem & Raw Data Audit
We use the **IBM Telco Customer Churn** dataset (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 customers, 21 columns). Before any transformation, `audit_raw_data()` checks for duplicates, nulls, whitespace, and category consistency:
- **Exact duplicate rows:** `0`
- **Duplicate `customerID`s:** `0`
- **Literal `NaN`s:** `0`
- **Blank `TotalCharges` strings:** `11` rows — and **100% of them have `tenure == 0`**.
- **Redundant category labels:** `1,526` rows use `"No internet service"` across 6 internet add-on columns (matching `InternetService == "No"` with `0` mismatches), and `682` rows use `"No phone service"` in `MultipleLines` (matching `PhoneService == "No"` with `0` mismatches).

### Cleaning Decisions (`clean_data()`)
1. **Strip whitespace** across all string columns (using `select_dtypes(include=["object", "string"])` for `pandas 3.x` compatibility).
2. **Convert `TotalCharges` to float** (`pd.to_numeric(..., errors="coerce")`). Impute the 11 `tenure == 0` blank values with **`0.0`**, because brand-new accounts have completed zero billing cycles (`tenure × MonthlyCharges = 0`).
3. **Encode target `Churn`** as `0` (`"No"`, 5,174 customers) and `1` (`"Yes"`, 1,869 customers — **26.54%** churn rate).
4. **Normalize redundant labels** (`"No internet service"` and `"No phone service"` → `"No"`) so downstream one-hot encoding avoids redundant, collinear dummy columns.
5. **Retain `customerID`** in `data/processed/telco_churn_clean.csv` for dashboard lookup, while `split_features_target()` drops it from all modeling feature matrices.

### Key EDA Findings (`notebooks/01_eda.ipynb`)
- **Revenue exposure:** The `26.54%` of customers who churned represent **`30.50%` of monthly recurring revenue** (`$139,131` of `$456,117`).
- **Contract type:** Month-to-month contracts churn at **`42.7%`** (`88.6%` of all churners) vs. **`11.3%`** (1-year) and **`2.8%`** (2-year).
- **Tenure:** First-year accounts (`0–12 mo`) churn at **`47.4%`**, with a median churner tenure of **`10` months** vs. **`38` months** retained.
- **Internet & payment:** Fiber optic (`41.9%` vs. `19.0%` DSL) and electronic check (`45.3%` vs. `15.2%–16.7%` auto-pay) are major risk segments.
- **Demographics, billing & add-ons:** Senior citizens churn at **`41.7%`** vs. **`23.6%`**; churners pay a median **`$79.65/mo`** vs. **`$64.43/mo`**; `OnlineSecurity` and `TechSupport` narrow churn by **`26–27` percentage points** among internet users.

---

## Step 2: Leak-Free Feature Engineering (`src/features.py`)

All feature creation and encoding live inside a scikit-learn `Pipeline` (`TelcoFeatureEngineer` → `ColumnTransformer`) so nothing ever touches the held-out test set during `fit()`:

- **`tenure_group`:** 12-month cohorts (`0-12 mo` … `61-72 mo`).
- **`num_addon_services`:** Count (`0`–`6`) of active internet add-ons (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).
- **`avg_monthly_charge_tenure`:** `TotalCharges / tenure` for `tenure > 0`, falling back to `MonthlyCharges` when `tenure == 0` to avoid division by zero.
- **`has_streaming`:** `1` if subscribed to `StreamingTV` or `StreamingMovies`, else `0`.
- **`is_auto_pay`:** `1` if `PaymentMethod` contains `"automatic"`, else `0`.
- **`ColumnTransformer`:** `StandardScaler()` on the `8` numeric features and `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on the `16` categorical features → **`48` transformed features** with `0` NaNs.

---

## Step 3: Modeling, Imbalance Handling & Threshold Tuning (`src/train.py`, `src/evaluate.py`, `notebooks/02_modeling.ipynb`)

1. **Split:** Stratified 80/20 train/test split (`random_state=42`): `5,634` train rows / `1,409` test rows (`26.54%` churn in both).
2. **Class imbalance:** Used native cost-sensitive weighting (`class_weight="balanced"` for Logistic Regression & Random Forest; `scale_pos_weight = 2.769` for XGBoost). Also ran a CV-only **SMOTE** ablation (`imblearn.pipeline.Pipeline` inside `StratifiedKFold`) on XGBoost, which scored lower (`CV ROC-AUC 0.8465` vs. `0.8496`, `CV PR-AUC 0.6591` vs. `0.6657`), confirming native class weighting performs better on this one-hot space.
3. **Hyperparameter tuning:** 5-fold `StratifiedKFold` `RandomizedSearchCV` refit on `roc_auc`.
4. **OOF threshold tuning (`src/evaluate.py`):** Computed out-of-fold probabilities on the **training set only** (`cross_val_predict`) and picked the threshold maximizing `F1` subject to `Recall >= 75%` — avoiding any test-set leakage.
5. **Results on held-out test set (`n = 1,409`):**

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Default `0.50` (Acc / Prec / Rec / F1) | OOF Thr | Tuned (Acc / Prec / Rec / F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** (`scale_pos_weight=2.769`) | **0.8496 ± 0.0116** | **0.8472** | **0.6657** | 0.7445 / 0.5118 / **0.8128** / 0.6281 | **0.55** | 0.7544 / 0.5259 / 0.7594 / 0.6214 |
| Random Forest | 0.8484 ± 0.0105 | 0.8441 | 0.6466 | 0.7530 / 0.5226 / 0.8021 / 0.6329 | 0.54 | 0.7686 / 0.5456 / 0.7674 / 0.6378 |
| Logistic Regression | 0.8477 ± 0.0104 | 0.8417 | 0.6430 | 0.7637 / 0.5419 / 0.7086 / 0.6141 | 0.41 | 0.7374 / 0.5034 / 0.7995 / 0.6178 |

6. **Saved artifacts:** `models/churn_pipeline.joblib` (418 KB full pipeline) and `models/metrics.json`.

---

## Step 4: Global & Per-Customer SHAP Explainability (`src/explain.py`)

- **Global importance:** Computed `shap.TreeExplainer` values and XGBoost built-in `gain` share (`reports/figures/12_shap_summary.png`, `13_shap_bar_importance.png`, `14_xgb_feature_importance.png`).
  - Top 5 global SHAP drivers: `Contract_Month-to-month` (`0.526`), `tenure` (`0.403`), `InternetService_Fiber optic` (`0.300`), `Contract_Two year` (`0.219`), `PaymentMethod_Electronic check` (`0.178`).
- **Per-customer explanations:** `explain_single_customer()` translates transformed features into plain-English statements grounded in each customer's actual values (e.g., `"On a month-to-month contract"`, `"Tenure: 1 month"`, `"Has fiber optic internet"`) and deduplicates complementary one-hot pairs, exporting top 3 risk reasons + strongest protective factor for all `7,043` customers to `data/processed/customer_shap_explanations.csv`.

---

## Step 5: Configurable Retention Engine (`src/retention.py`)

- **Risk tiers (`assign_risk_tier()`):** Configurable thresholds defaulting to **High** (`>= 0.60`: `2,346` accounts, `58%` actual churn), **Medium** (`0.30–0.60`: `1,641` accounts, `22%` actual churn), **Low** (`< 0.30`: `3,056` accounts, `4%` actual churn).
- **Rule-based playbooks (`recommend_actions_for_row()`):** Evaluates business rules (month-to-month + high bill → discounted 1-year contract; fiber + missing security/support → free 3-month bundle; electronic check → auto-pay incentive; tenure `< 6` mo → onboarding call; senior + no tech support → priority senior plan) and boosts priority when aligned with top SHAP reasons.
- **Financial & ROI model (`apply_retention_economics()`):**
  - `revenue_at_risk = churn_probability × MonthlyCharges × 12`
  - `gross_revenue_saved = revenue_at_risk × retention_success_rate` (default `25%`)
  - `estimated_offer_cost = offer_cost_usd + (revenue_at_risk × discount_pct)` (default `$15` + `5%` for High/Medium targets)
  - `estimated_revenue_saved = gross_revenue_saved − estimated_offer_cost` → **`$396,654.67` net saved (`228.1%` ROI)** on `$2,535,493.97` total revenue at risk.

---

## Step 6: Interactive Streamlit Dashboard (`app/streamlit_app.py`)

Built with **Streamlit + Plotly**, `@st.cache_resource` / `@st.cache_data`, and consistent semantic colors (**red** = High, **amber** = Medium, **green** = Low):
1. **Executive Overview:** KPI cards and interactive segment churn & action-play charts.
2. **High-Risk Customers:** Multi-select filters, tenure slider, ID search, sort controls, CSV download, and customer detail panel with probability gauge, SHAP chart, and actions.
3. **Churn Drivers:** Interactive Global SHAP vs. XGBoost Gain charts, beeswarm plot, and business takeaways.
4. **Retention Simulator:** Live sliders for retention success rate, discount %, flat offer cost, risk thresholds, and target tiers with break-even sensitivity curve.
5. **Model Performance:** 3-model comparison table, SMOTE ablation note, interactive ROC/PR curves, and live confusion matrix explorer.
6. **Predict a Customer:** Live scoring form computing probability, risk tier, TreeExplainer SHAP reasons, and retention actions in real time.

---

## Step 7: Automated Tests & Reproducibility (`tests/`, `pytest.ini`)

- **`tests/test_data_prep.py`:** Blank `TotalCharges` imputation, target validation, ID separation, tenure buckets, and real CSV audit assertions.
- **`tests/test_pipeline.py`:** Engineered feature values, `tenure == 0` fallback, unseen category handling, saved `.joblib` batch vs. single-row parity, and SHAP top-3 uniqueness.
- **`tests/test_retention.py`:** Tier thresholds, invalid threshold `ValueError`, rule matching, and exact ROI arithmetic.
- **Run tests:** `pytest` (`11 passed` in `~4.7s`).
