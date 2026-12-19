# Customer Churn Prediction & Retention Dashboard

## Problem Statement
Subscription telecom businesses lose far more value when high-ARPU customers churn unexpectedly than the cost of proactive retention outreach. This project predicts individual customer churn risk, explains **why** each customer is at risk using **SHAP**, maps accounts to targeted retention offers, and estimates retention **ROI** in an interactive **Streamlit + Plotly** dashboard.

---

## Dataset
- **Source:** IBM Telco Customer Churn (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Size:** 7,043 customers, 21 columns (`1,869` churned = **`26.54%`**, representing **`30.50%` of total monthly recurring revenue**).
- **Data cleaning (`src/data_prep.py`):** Imputed 11 blank `TotalCharges` strings (`tenure == 0`) with `0.0`, encoded `Churn` as `0/1`, normalized redundant `"No internet service"` / `"No phone service"` labels to `"No"`, and separated `customerID` from model features while retaining it for dashboard lookup.

---

## Approach
1. **Exploratory Data Analysis (`notebooks/01_eda.ipynb`):** Audited data quality and analyzed churn across contract length, tenure cohorts, internet service, payment method, senior status, monthly charges, and add-on services.
2. **Leak-Free Feature Engineering (`src/features.py`):** Built `TelcoFeatureEngineer` + `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) inside a scikit-learn `Pipeline`, adding `tenure_group`, `num_addon_services`, `avg_monthly_charge_tenure`, `has_streaming`, and `is_auto_pay` (`48` total features).
3. **Modeling & Threshold Tuning (`src/train.py`, `src/evaluate.py`, `notebooks/02_modeling.ipynb`):** Stratified 80/20 split (`seed=42`), 5-fold `RandomizedSearchCV` across Logistic Regression, Random Forest, and XGBoost with class-imbalance weighting (`scale_pos_weight = 2.769`), CV-only SMOTE ablation, and out-of-fold (OOF) threshold tuning (`0.55`).
4. **Explainability (`src/explain.py`):** Global XGBoost Gain + `TreeExplainer` SHAP rankings and plain-English top-3 risk reasons per customer.
5. **Retention Strategy & Dashboard (`src/retention.py`, `app/streamlit_app.py`):** Configurable High/Medium/Low risk tiers, rule-based retention playbooks, revenue-at-risk / ROI simulator, and 6-page interactive dashboard.

---

## Project Structure

```text
churn-project/
├── data/
│   ├── raw/                        # Place WA_Fn-UseC_-Telco-Customer-Churn.csv here
│   └── processed/                  # Cleaned dataset, test predictions, SHAP reasons, retention plan
├── notebooks/
│   ├── 01_eda.ipynb                # Data audit, cleaning decisions, EDA charts & 8 insights
│   └── 02_modeling.ipynb           # Features, model comparison, threshold tuning, SHAP & reload check
├── src/
│   ├── data_prep.py                # Loading, auditing, cleaning, target encoding, tenure buckets
│   ├── features.py                 # TelcoFeatureEngineer + ColumnTransformer pipeline
│   ├── evaluate.py                 # Metrics, OOF threshold tuning & diagnostic plots
│   ├── train.py                    # Stratified 80/20 split, RandomizedSearchCV, SMOTE ablation, export
│   ├── explain.py                  # Global SHAP/XGBoost Gain importance & per-customer top-3 reasons
│   └── retention.py                # Configurable risk tiers, rule-based actions & revenue ROI engine
├── models/
│   ├── churn_pipeline.joblib       # Full fitted sklearn Pipeline (features -> preprocess -> XGBoost)
│   └── metrics.json                # All CV/test metrics, params, threshold & SHAP metadata
├── app/
│   └── streamlit_app.py            # 6-page interactive Streamlit + Plotly dashboard
├── reports/
│   └── figures/                    # 15 saved EDA, modeling & SHAP figures
├── requirements.txt                # Pinned UTF-8 dependencies
└── README.md
```

---

## Quickstart

### 1. Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Reproduce Pipeline & Tests End-to-End
```powershell
pytest                       # Runs 11 unit/integration tests in tests/
python src/data_prep.py      # Generates data/processed/telco_churn_clean.csv
python src/train.py          # Trains, tunes & saves models/churn_pipeline.joblib + metrics.json
python src/explain.py        # Computes global & per-customer SHAP explanations
python src/retention.py      # Generates data/processed/retention_plan.csv
```

### 3. Launch the Dashboard
```powershell
streamlit run app/streamlit_app.py
```

---

## Key Results Summary

### Data Audit & Cleaning (`src/data_prep.py`, `notebooks/01_eda.ipynb`)
- **7,043 rows × 21 columns**, `0` duplicate rows, `0` duplicate `customerID`s.
- All **11** blank `TotalCharges` strings belong strictly to brand-new customers (`tenure == 0`) and were imputed to **`0.0`** (consistent with zero billed cycles).
- Target `Churn` encoded as `0` (`5,174` retained) / `1` (`1,869` churned, **`26.54%`** overall churn rate; **`30.50%`** of total MRR).
- Redundant `"No internet service"` (`1,526` rows across 6 add-ons) and `"No phone service"` (`682` rows in `MultipleLines`) matched parent columns with `0` mismatches and were normalized to `"No"`.

### Model Comparison (Stratified 80/20 Split, `seed=42`, 5-Fold `RandomizedSearchCV`)
| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Default `0.50` (Acc / Prec / Rec / F1) | OOF Thr | Tuned (Acc / Prec / Rec / F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** (`scale_pos_weight=2.769`) | **0.8496 ± 0.0116** | **0.8472** | **0.6657** | 0.7445 / 0.5118 / **0.8128** / 0.6281 | **0.55** | 0.7544 / 0.5259 / 0.7594 / 0.6214 |
| Random Forest (`class_weight`) | 0.8484 ± 0.0105 | 0.8441 | 0.6466 | 0.7530 / 0.5226 / 0.8021 / 0.6329 | 0.54 | 0.7686 / 0.5456 / 0.7674 / 0.6378 |
| Logistic Regression (`class_weight`) | 0.8477 ± 0.0104 | 0.8417 | 0.6430 | 0.7637 / 0.5419 / 0.7086 / 0.6141 | 0.41 | 0.7374 / 0.5034 / 0.7995 / 0.6178 |

- **SMOTE CV ablation (XGBoost):** Applying SMOTE strictly inside CV folds scored `CV ROC-AUC 0.8465`, `CV PR-AUC 0.6591`, `CV Recall 0.7264` — weaker than native `scale_pos_weight=2.769`, so class weighting was retained.
- **Top 5 Global SHAP Drivers:** `Contract_Month-to-month` (`0.526`), `tenure` (`0.403`), `InternetService_Fiber optic` (`0.300`), `Contract_Two year` (`0.219`), `PaymentMethod_Electronic check` (`0.178`).

### Retention Strategy Defaults (`src/retention.py`)
- **Risk tiers:** High (`>= 0.60`: `2,346` accounts, `58%` actual churn), Medium (`0.30–0.60`: `1,641` accounts, `22%` actual churn), Low (`< 0.30`: `3,056` accounts, `4%` actual churn).
- **Default economics** (`25%` retention success rate, `5%` discount, `$15` flat offer cost, targeting High + Medium):
  - Annual Revenue at Risk: **`$2,535,493.97`**
  - Estimated Offer Cost: **`$173,920.04`**
  - Estimated Net Annual Revenue Saved: **`$396,654.67` (`228.1%` ROI)**

> **Calibration caveat:** Because XGBoost uses `scale_pos_weight = 2.769` to maximize churner recall, raw probabilities are shifted upward versus historical churn rates (e.g., `77%` avg predicted vs. `58%` actual in High tier). Treat `revenue_at_risk` as a conservative risk-weighted upper bound unless probabilities are post-calibrated (e.g., Platt or isotonic scaling).

---

## Dashboard Pages (`app/streamlit_app.py`)
1. **Executive Overview** — KPI cards (customers, churn rate, high-risk count, monthly revenue at risk, estimated annual revenue saved) + interactive Plotly segment charts.
2. **High-Risk Customers** — Filterable, sortable retention queue with CSV download and a per-customer detail panel (gauge, top 3 SHAP risk reasons, protective factor, and recommended actions).
3. **Churn Drivers** — Interactive Global SHAP and XGBoost Gain charts, SHAP beeswarm summary, and plain-English takeaways.
4. **Retention Simulator** — Live sliders for retention success rate, discount %, flat offer cost, risk thresholds, and target tiers with ROI and break-even sensitivity curves.
5. **Model Performance** — 3-model comparison table, SMOTE ablation summary, interactive ROC/PR curves, and live confusion matrix explorer.
6. **Predict a Customer** — Form for entering any customer profile to receive live churn probability, risk tier, SHAP explanation, and retention recommendations.

![Live Predict a Customer Dashboard](reports/figures/dashboard_predict_customer.png)

---

## Key Findings
- **Contract commitment dominates retention:** Month-to-month subscribers churn at **`42.7%`** (`88.6%` of all churners) vs. **`11.3%`** (1-year) and **`2.8%`** (2-year).
- **Early lifecycle is highest risk:** **`47.4%`** of customers in months `0–12` churn (median churner tenure: **`10` mo** vs. **`38` mo** retained).
- **Fiber & electronic check stand out:** Fiber optic accounts churn at **`41.9%`** (vs. `19.0%` DSL) and electronic check payers churn at **`45.3%`** (vs. `15.2%–16.7%` auto-pay).
- **Security/support add-ons anchor customers:** `OnlineSecurity` (`14.6%` vs. `41.8%`) and `TechSupport` (`15.2%` vs. `41.6%`) cut churn by `26–27` percentage points among internet users.

---

## Limitations & Next Steps
- **Unadjusted `scale_pos_weight` probabilities:** Training XGBoost with `scale_pos_weight = 2.769` improves recall but shifts raw predicted probabilities upward (`77%` avg predicted vs. `58%` actual churn in High tier). Adding post-hoc **Platt or isotonic calibration** (`CalibratedClassifierCV`) would align `revenue_at_risk` directly to empirical churn rates.
- **Static cross-sectional snapshot:** The dataset has no time-series usage logs, support ticket history, or campaign response data; retention save rates (`25%` default) are scenario assumptions rather than A/B-tested uplift.
- **Next steps:** Run controlled A/B retention pilots on High-risk segments to measure true uplift, log production predictions for drift monitoring, and containerize the Streamlit app with Docker for deployment.

For a full module-by-module walkthrough, see [PROJECT_WALKTHROUGH.md](PROJECT_WALKTHROUGH.md).
