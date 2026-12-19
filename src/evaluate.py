"""Evaluation metrics, threshold optimization, and diagnostic plot helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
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

PALETTE = {
    "Logistic Regression": "#2B6CB0",
    "Random Forest": "#2F855A",
    "XGBoost": "#D64545",
    "XGBoost (SMOTE)": "#C05621",
}


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute core binary classification metrics at a given probability threshold."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true_arr, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_proba)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def build_threshold_table(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    thresholds: np.ndarray | None = None,
    avg_churn_value: float = 890.0,
    retention_offer_cost: float = 100.0,
    save_rate: float = 0.30,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, alert rate, and expected business value across thresholds.

    Expected net value per flagged customer:
      - True Positive: save_rate * avg_churn_value - retention_offer_cost
      - False Positive: -retention_offer_cost
      - False Negative / True Negative: 0 (baseline: no offer sent)
    Default illustrative assumptions:
      - avg_churn_value ~$890 (~12 months of ~$74 avg churned monthly revenue)
      - retention_offer_cost = $100 per targeted customer
      - save_rate = 30% of contacted true churners retained
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.15, 0.86, 0.01), 2)

    y_true_arr = np.asarray(y_true).astype(int)
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        cm = confusion_matrix(y_true_arr, y_pred)
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        prec = precision_score(y_true_arr, y_pred, zero_division=0)
        rec = recall_score(y_true_arr, y_pred, zero_division=0)
        f1 = f1_score(y_true_arr, y_pred, zero_division=0)
        acc = accuracy_score(y_true_arr, y_pred)
        flagged_pct = float(y_pred.mean())
        net_value = tp * (save_rate * avg_churn_value - retention_offer_cost) - fp * retention_offer_cost
        rows.append(
            {
                "threshold": float(t),
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "flagged_pct": flagged_pct,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "net_value_usd": float(net_value),
            }
        )
    return pd.DataFrame(rows)


def select_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    min_recall: float = 0.75,
) -> tuple[float, pd.DataFrame, str]:
    """Select decision threshold strictly from CV out-of-fold predictions.

    Strategy: maximize F1 among thresholds achieving at least `min_recall`
    on churners (reflecting that missing a churner costs more than offering
    a retention incentive to a loyal customer). Falls back to max-F1 if none
    meets `min_recall`.
    """
    table = build_threshold_table(y_true, y_proba)
    candidates = table[table["recall"] >= min_recall]
    if not candidates.empty:
        best_row = candidates.loc[candidates["f1"].idxmax()]
        rationale = (
            f"Maximizes F1 ({best_row['f1']:.3f}) subject to Recall >= {min_recall:.0%} "
            f"on CV out-of-fold predictions (OOF Recall={best_row['recall']:.3f}, "
            f"Precision={best_row['precision']:.3f}, flagged={best_row['flagged_pct']:.1%})."
        )
    else:
        best_row = table.loc[table["f1"].idxmax()]
        rationale = (
            f"Maximizes F1 ({best_row['f1']:.3f}) on CV out-of-fold predictions "
            f"(OOF Recall={best_row['recall']:.3f}, Precision={best_row['precision']:.3f})."
        )
    return float(best_row["threshold"]), table, rationale


def plot_roc_and_pr_curves(
    y_test: np.ndarray | pd.Series,
    model_probas: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """Save side-by-side ROC and Precision-Recall curves for all evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    y_arr = np.asarray(y_test).astype(int)
    pos_rate = float(y_arr.mean())

    for name, proba in model_probas.items():
        color = PALETTE.get(name, "#4A5568")
        fpr, tpr, _ = roc_curve(y_arr, proba)
        roc_auc = roc_auc_score(y_arr, proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})", color=color, linewidth=2.2)

        prec, rec, _ = precision_recall_curve(y_arr, proba)
        pr_auc = average_precision_score(y_arr, proba)
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc:.3f})", color=color, linewidth=2.2)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#718096", linewidth=1.2, label="Random baseline")
    axes[0].set_title("ROC Curves (Held-Out Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(alpha=0.35)

    axes[1].axhline(pos_rate, linestyle="--", color="#718096", linewidth=1.2, label=f"No-skill ({pos_rate:.2f})")
    axes[1].set_title("Precision-Recall Curves (Held-Out Test Set)")
    axes[1].set_xlabel("Recall (Churners Caught)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", frameon=True)
    axes[1].grid(alpha=0.35)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    y_test: np.ndarray | pd.Series,
    model_probas: dict[str, np.ndarray],
    thresholds: dict[str, float],
    save_path: Path,
) -> None:
    """Save side-by-side confusion matrices for all models."""
    n = len(model_probas)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.1))
    if n == 1:
        axes = [axes]

    y_arr = np.asarray(y_test).astype(int)
    for ax, (name, proba) in zip(axes, model_probas.items()):
        t = thresholds[name]
        y_pred = (proba >= t).astype(int)
        cm = confusion_matrix(y_arr, y_pred)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        annot = np.array(
            [[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        )
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() * 0.55 else "#1A202C"
                ax.text(j, i, annot[i, j], ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred: Stay", "Pred: Churn"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual: Stay", "Actual: Churn"])
        rec = recall_score(y_arr, y_pred)
        prec = precision_score(y_arr, y_pred, zero_division=0)
        ax.set_title(f"{name}\n(thr={t:.2f} | Rec={rec:.2f}, Prec={prec:.2f})", fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_tuning(
    threshold_df: pd.DataFrame,
    chosen_threshold: float,
    model_name: str,
    save_path: Path,
) -> None:
    """Plot precision, recall, F1, and expected retention value across thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    axes[0].plot(threshold_df["threshold"], threshold_df["precision"], label="Precision", color="#2B6CB0", linewidth=2)
    axes[0].plot(threshold_df["threshold"], threshold_df["recall"], label="Recall (Churners)", color="#D64545", linewidth=2)
    axes[0].plot(threshold_df["threshold"], threshold_df["f1"], label="F1 Score", color="#2F855A", linewidth=2)
    axes[0].axvline(chosen_threshold, color="#1A202C", linestyle="--", linewidth=1.6, label=f"Chosen thr = {chosen_threshold:.2f}")
    axes[0].axvline(0.50, color="#A0AEC0", linestyle=":", linewidth=1.3, label="Default thr = 0.50")
    axes[0].set_title(f"OOF Threshold Trade-Off — {model_name}")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(loc="lower left", frameon=True, fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].plot(threshold_df["threshold"], threshold_df["net_value_usd"], color="#C05621", linewidth=2.2, label="Est. Net Value (OOF)")
    axes[1].axvline(chosen_threshold, color="#1A202C", linestyle="--", linewidth=1.6, label=f"Chosen thr = {chosen_threshold:.2f}")
    axes[1].axhline(0, color="#A0AEC0", linestyle=":", linewidth=1.2)
    axes[1].set_title("Illustrative Net Retention Value vs. Threshold (OOF)")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Estimated Net Value (USD)")
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[1].legend(loc="lower center", frameon=True, fontsize=9)
    axes[1].grid(alpha=0.3)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
