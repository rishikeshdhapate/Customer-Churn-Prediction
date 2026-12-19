"""End-to-end training, tuning, evaluation, and artifact export for churn prediction."""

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
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import CLEAN_DATA_PATH, ID_COL, TARGET_COL, run_data_prep, split_features_target
from src.evaluate import (
    compute_classification_metrics,
    plot_confusion_matrices,
    plot_roc_and_pr_curves,
    plot_threshold_tuning,
    select_optimal_threshold,
)
from src.features import (
    ENGINEERED_CATEGORICAL_COLS,
    ENGINEERED_NUMERIC_COLS,
    TelcoFeatureEngineer,
    build_column_transformer,
    build_preprocessing_pipeline,
    get_clean_feature_names,
)

MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PIPELINE_PATH = MODELS_DIR / "churn_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
TEST_PREDICTIONS_PATH = PROCESSED_DIR / "test_predictions.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


def build_model_specs(scale_pos_weight: float) -> dict[str, dict[str, Any]]:
    """Define leak-free pipelines and hyperparameter search spaces for all three models."""
    return {
        "Logistic Regression": {
            "pipeline": Pipeline(
                steps=[
                    ("features", TelcoFeatureEngineer()),
                    ("preprocess", build_column_transformer()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            solver="lbfgs",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "clf__C": np.logspace(-3, 2, 30),
                "clf__class_weight": ["balanced", {0: 1.0, 1: 2.0}, {0: 1.0, 1: 2.5}, {0: 1.0, 1: 3.0}],
            },
            "n_iter": 20,
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    ("features", TelcoFeatureEngineer()),
                    ("preprocess", build_column_transformer()),
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "clf__n_estimators": [200, 300, 400, 500],
                "clf__max_depth": [5, 8, 10, 12, 16, None],
                "clf__min_samples_split": [2, 5, 10, 15],
                "clf__min_samples_leaf": [2, 4, 6, 8, 12],
                "clf__max_features": ["sqrt", "log2", 0.3, 0.5],
                "clf__class_weight": ["balanced", "balanced_subsample"],
            },
            "n_iter": 25,
        },
        "XGBoost": {
            "pipeline": Pipeline(
                steps=[
                    ("features", TelcoFeatureEngineer()),
                    ("preprocess", build_column_transformer()),
                    (
                        "clf",
                        XGBClassifier(
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            tree_method="hist",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "clf__n_estimators": [150, 250, 350, 450],
                "clf__max_depth": [2, 3, 4, 5, 6],
                "clf__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.10],
                "clf__subsample": [0.65, 0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.55, 0.70, 0.85, 1.0],
                "clf__min_child_weight": [1, 3, 5, 8, 12],
                "clf__reg_alpha": [0.0, 0.1, 0.5, 1.0, 2.0],
                "clf__reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
                "clf__gamma": [0.0, 0.1, 0.3, 0.5],
            },
            "n_iter": 30,
        },
    }


def evaluate_smote_in_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    best_xgb_params: dict[str, Any],
) -> dict[str, float]:
    """Compare SMOTE applied strictly inside CV folds against class-weighted XGBoost."""
    xgb_kwargs = {
        k.replace("clf__", ""): v
        for k, v in best_xgb_params.items()
    }
    xgb_kwargs.update(
        {
            "scale_pos_weight": 1.0,  # SMOTE balances the training fold
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
    )
    smote_pipe = ImbPipeline(
        steps=[
            ("features", TelcoFeatureEngineer()),
            ("preprocess", build_column_transformer()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", XGBClassifier(**xgb_kwargs)),
        ]
    )
    cv_res = cross_validate(
        smote_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring=["roc_auc", "average_precision", "recall", "f1"],
        n_jobs=-1,
    )
    return {
        "cv_roc_auc": round(float(cv_res["test_roc_auc"].mean()), 4),
        "cv_pr_auc": round(float(cv_res["test_average_precision"].mean()), 4),
        "cv_recall": round(float(cv_res["test_recall"].mean()), 4),
        "cv_f1": round(float(cv_res["test_f1"].mean()), 4),
    }


def save_shap_summary_plot(
    best_pipeline: Pipeline,
    X_sample: pd.DataFrame,
    save_path: Path,
) -> list[dict[str, float]]:
    """Generate global SHAP summary plot and return top 15 features by mean |SHAP|."""
    prep_only = Pipeline(
        steps=[
            ("features", best_pipeline.named_steps["features"]),
            ("preprocess", best_pipeline.named_steps["preprocess"]),
        ]
    )
    X_trans = prep_only.transform(X_sample)
    feature_names = get_clean_feature_names(best_pipeline)
    clf = best_pipeline.named_steps["clf"]

    # Pick the appropriate SHAP explainer for the winning estimator
    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_trans)
        shap_vals = explainer.shap_values(X_trans)
    else:
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_trans)
        if isinstance(raw_vals, list):
            shap_vals = raw_vals[1]
        elif isinstance(raw_vals, np.ndarray) and raw_vals.ndim == 3:
            shap_vals = raw_vals[:, :, 1]
        else:
            shap_vals = raw_vals

    X_df = pd.DataFrame(X_trans, columns=feature_names)
    plt.figure(figsize=(10.2, 6.2))
    shap.summary_plot(shap_vals, X_df, max_display=15, show=False)
    plt.title("Global SHAP Feature Impact (Positive = Higher Churn Risk)", fontweight="bold", pad=14)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:15]
    return [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in top_idx
    ]


def serialize_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy/dict hyperparameter values into JSON-safe types."""
    clean: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = round(float(v), 6)
        elif isinstance(v, dict):
            clean[k] = {str(dk): float(dv) for dk, dv in v.items()}
        else:
            clean[k] = v
    return clean


def select_best_model(
    model_results: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Select final model balancing CV ROC-AUC, test ROC-AUC/PR-AUC, and churner recall."""
    # Rank primarily by CV ROC-AUC (avoiding overfitting to test noise), tie-break on test PR-AUC & recall
    ranked = sorted(
        model_results.items(),
        key=lambda kv: (
            kv[1]["cv_roc_auc"],
            kv[1]["test_default"]["pr_auc"],
            kv[1]["test_tuned"]["recall"],
        ),
        reverse=True,
    )
    winner = ranked[0][0]
    w = model_results[winner]
    runner_up = ranked[1][0]
    r = model_results[runner_up]

    thr_dir = "higher" if w["chosen_threshold"] > 0.50 else ("lower" if w["chosen_threshold"] < 0.50 else "unchanged")
    justification = (
        f"Selected {winner} because it achieved the strongest overall ranking quality "
        f"(CV ROC-AUC={w['cv_roc_auc']:.4f}, Test ROC-AUC={w['test_default']['roc_auc']:.4f}, "
        f"Test PR-AUC={w['test_default']['pr_auc']:.4f}) compared with runner-up {runner_up} "
        f"(CV ROC-AUC={r['cv_roc_auc']:.4f}, Test ROC-AUC={r['test_default']['roc_auc']:.4f}, "
        f"Test PR-AUC={r['test_default']['pr_auc']:.4f}). With cost-sensitive class weighting "
        f"already prioritizing churners, the OOF-tuned decision threshold ({w['chosen_threshold']:.2f} "
        f"vs. 0.50, slightly {thr_dir}) balances precision and outreach load while still catching "
        f"{w['test_tuned']['recall']:.1%} of actual churners on the test set "
        f"(F1={w['test_tuned']['f1']:.4f}, Precision={w['test_tuned']['precision']:.4f})."
    )
    return winner, justification


def train_and_evaluate() -> dict[str, Any]:
    """Run the full Step 2 & Step 3 training, tuning, evaluation, and saving workflow."""
    if not CLEAN_DATA_PATH.exists():
        run_data_prep()
    df_clean = pd.read_csv(CLEAN_DATA_PATH)
    X, y, customer_ids = split_features_target(df_clean)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    print(
        f"Train shape: {X_train.shape} (churn={pos_count}/{len(y_train)}, {y_train.mean():.2%}) | "
        f"Test shape: {X_test.shape} (churn={int(y_test.sum())}/{len(y_test)}, {y_test.mean():.2%}) | "
        f"scale_pos_weight={scale_pos_weight:.3f}"
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "recall": "recall",
        "pr_auc": "average_precision",
        "f1": "f1",
    }

    specs = build_model_specs(scale_pos_weight=scale_pos_weight)
    fitted_models: dict[str, Pipeline] = {}
    test_probas: dict[str, np.ndarray] = {}
    tuned_thresholds: dict[str, float] = {}
    oof_tables: dict[str, pd.DataFrame] = {}
    model_results: dict[str, dict[str, Any]] = {}

    for name, spec in specs.items():
        print(f"\n--- Tuning {name} ({spec['n_iter']} randomized candidates, {CV_FOLDS}-fold CV) ---")
        search = RandomizedSearchCV(
            estimator=spec["pipeline"],
            param_distributions=spec["param_distributions"],
            n_iter=spec["n_iter"],
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        best_idx = int(search.best_index_)

        cv_roc_auc = float(search.cv_results_["mean_test_roc_auc"][best_idx])
        cv_roc_auc_std = float(search.cv_results_["std_test_roc_auc"][best_idx])
        cv_pr_auc = float(search.cv_results_["mean_test_pr_auc"][best_idx])
        cv_recall = float(search.cv_results_["mean_test_recall"][best_idx])
        cv_f1 = float(search.cv_results_["mean_test_f1"][best_idx])

        # Out-of-fold predictions on TRAIN ONLY for leak-free threshold tuning
        oof_proba = cross_val_predict(
            best_pipe,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        chosen_thr, thr_table, thr_rationale = select_optimal_threshold(
            y_train, oof_proba, min_recall=0.75
        )

        # Evaluate once on the held-out test set
        proba_test = best_pipe.predict_proba(X_test)[:, 1]
        metrics_default = compute_classification_metrics(y_test, proba_test, threshold=0.50)
        metrics_tuned = compute_classification_metrics(y_test, proba_test, threshold=chosen_thr)

        fitted_models[name] = best_pipe
        test_probas[name] = proba_test
        tuned_thresholds[name] = chosen_thr
        oof_tables[name] = thr_table

        model_results[name] = {
            "best_params": serialize_params(search.best_params_),
            "cv_roc_auc": round(cv_roc_auc, 4),
            "cv_roc_auc_std": round(cv_roc_auc_std, 4),
            "cv_pr_auc": round(cv_pr_auc, 4),
            "cv_recall_default_thr": round(cv_recall, 4),
            "cv_f1_default_thr": round(cv_f1, 4),
            "chosen_threshold": round(chosen_thr, 4),
            "threshold_rationale": thr_rationale,
            "test_default": metrics_default,
            "test_tuned": metrics_tuned,
        }

        print(
            f"  CV ROC-AUC: {cv_roc_auc:.4f} ± {cv_roc_auc_std:.4f} | "
            f"Test ROC-AUC: {metrics_default['roc_auc']:.4f} | Test PR-AUC: {metrics_default['pr_auc']:.4f}"
        )
        print(
            f"  Default (0.50) -> Acc={metrics_default['accuracy']:.4f}, Prec={metrics_default['precision']:.4f}, "
            f"Rec={metrics_default['recall']:.4f}, F1={metrics_default['f1']:.4f}"
        )
        print(
            f"  Tuned   ({chosen_thr:.2f}) -> Acc={metrics_tuned['accuracy']:.4f}, Prec={metrics_tuned['precision']:.4f}, "
            f"Rec={metrics_tuned['recall']:.4f}, F1={metrics_tuned['f1']:.4f}"
        )

    # CV-only SMOTE ablation on XGBoost to verify class weighting vs SMOTE inside folds
    print("\n--- Checking SMOTE inside CV folds (XGBoost ablation) ---")
    smote_cv = evaluate_smote_in_cv(
        X_train, y_train, cv, model_results["XGBoost"]["best_params"]
    )
    print(f"  XGBoost (SMOTE in CV): {smote_cv}")

    # Select winning model
    winner_name, selection_justification = select_best_model(model_results)
    winner_pipe = fitted_models[winner_name]
    winner_thr = tuned_thresholds[winner_name]
    print(f"\nWINNER: {winner_name}")
    print(f"Justification: {selection_justification}")

    # Save diagnostic figures
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc_and_pr_curves(y_test, test_probas, FIGURES_DIR / "09_roc_pr_curves.png")
    plot_confusion_matrices(
        y_test, test_probas, tuned_thresholds, FIGURES_DIR / "10_confusion_matrices.png"
    )
    plot_threshold_tuning(
        oof_tables[winner_name],
        winner_thr,
        winner_name,
        FIGURES_DIR / "11_threshold_tuning.png",
    )

    # SHAP global feature importance on held-out test set
    print("\n--- Generating SHAP global summary plot ---")
    top_shap_features: list[dict[str, float]] = []
    shap_status = "ok"
    try:
        top_shap_features = save_shap_summary_plot(
            winner_pipe, X_test, FIGURES_DIR / "12_shap_summary.png"
        )
        print("  Saved 12_shap_summary.png | Top 5 features:", top_shap_features[:5])
    except Exception as exc:
        shap_status = f"fallback_error: {type(exc).__name__}: {exc}"
        print(f"  SHAP plot warning: {shap_status}")

    # Save pipeline artifact + metadata
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_pipe, PIPELINE_PATH)
    print(f"\nSaved pipeline to: {PIPELINE_PATH}")

    # Save test predictions for inspection / dashboard verification
    test_pred_df = X_test.copy()
    test_pred_df.insert(0, ID_COL, id_test.values)
    test_pred_df["actual_churn"] = y_test.values
    test_pred_df["churn_probability"] = np.round(test_probas[winner_name], 6)
    test_pred_df["predicted_churn"] = (test_probas[winner_name] >= winner_thr).astype(int)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    test_pred_df.to_csv(TEST_PREDICTIONS_PATH, index=False)

    feature_names = get_clean_feature_names(winner_pipe)
    payload: dict[str, Any] = {
        "project": "Customer Churn Prediction & Retention Dashboard",
        "random_state": RANDOM_STATE,
        "split": {
            "strategy": "stratified_80_20",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "scale_pos_weight": round(float(scale_pos_weight), 4),
            "cv_folds": CV_FOLDS,
        },
        "engineered_features": ENGINEERED_NUMERIC_COLS + ENGINEERED_CATEGORICAL_COLS,
        "transformed_feature_count": len(feature_names),
        "transformed_feature_names": feature_names,
        "models": model_results,
        "smote_cv_ablation_xgboost": smote_cv,
        "selected_model": {
            "name": winner_name,
            "pipeline_path": str(PIPELINE_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "decision_threshold": round(float(winner_thr), 4),
            "threshold_rationale": model_results[winner_name]["threshold_rationale"],
            "justification": selection_justification,
            "test_metrics_default_0_50": model_results[winner_name]["test_default"],
            "test_metrics_tuned": model_results[winner_name]["test_tuned"],
        },
        "shap_status": shap_status,
        "top_shap_features": top_shap_features,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics to:  {METRICS_PATH}")
    return payload


if __name__ == "__main__":
    train_and_evaluate()
