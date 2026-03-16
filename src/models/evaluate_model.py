"""
Evaluate all trained models and select the best by ROC-AUC.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve,
)

from src.config.config import MODELS_DIR, BEST_MODEL_PATH
from src.utils.logger  import get_logger

log = get_logger("evaluate_model")

PLOTS_DIR = MODELS_DIR.parent / "reports" / "figures"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_all(fitted_models: dict,
                 X_test:  np.ndarray,
                 y_test:  np.ndarray) -> pd.DataFrame:
    """
    Compute metrics for every fitted model.

    Returns
    -------
    results_df : DataFrame sorted by ROC-AUC descending
    """
    rows = []
    for name, clf in fitted_models.items():
        y_pred  = clf.predict(X_test)
        y_proba = (
            clf.predict_proba(X_test)[:, 1]
            if hasattr(clf, "predict_proba")
            else clf.decision_function(X_test)
        )
        row = {
            "model":     name,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred, zero_division=0),
            "f1":        f1_score(y_test, y_pred, zero_division=0),
            "roc_auc":   roc_auc_score(y_test, y_proba),
        }
        rows.append(row)
        log.info(
            "%-22s  acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f  auc=%.4f",
            name, row["accuracy"], row["precision"],
            row["recall"], row["f1"], row["roc_auc"],
        )

    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return df


def select_best_model(results_df: pd.DataFrame,
                      fitted_models: dict):
    """Return (best_name, best_estimator) based on ROC-AUC."""
    best_name = results_df.iloc[0]["model"]
    best_clf  = fitted_models[best_name]
    log.info("Best model: %s  (ROC-AUC=%.4f)", best_name, results_df.iloc[0]["roc_auc"])
    return best_name, best_clf


def save_best_model(clf, path: Path = BEST_MODEL_PATH) -> None:
    joblib.dump(clf, path)
    log.info("Best model saved → %s", path)


# ── Visualisation helpers ─────────────────────────────────────────────────────

def plot_confusion_matrix(clf, X_test, y_test, name: str) -> None:
    cm = confusion_matrix(y_test, clf.predict(X_test))
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Default", "Default"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    path = PLOTS_DIR / f"cm_{name}.png"
    plt.savefig(path, dpi=120)
    plt.close()
    log.info("Saved confusion matrix → %s", path)


def plot_roc_curves(fitted_models: dict, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, clf in fitted_models.items():
        if hasattr(clf, "predict_proba"):
            fpr, tpr, _ = roc_curve(y_test, clf.predict_proba(X_test)[:, 1])
            auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
            ax.plot(fpr, tpr, lw=1.5, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    path = PLOTS_DIR / "roc_curves.png"
    plt.savefig(path, dpi=120)
    plt.close()
    log.info("Saved ROC curves → %s", path)


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    melted = results_df.melt(id_vars="model", value_vars=metrics,
                             var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    path = PLOTS_DIR / "model_comparison.png"
    plt.savefig(path, dpi=120)
    plt.close()
    log.info("Saved model comparison → %s", path)
