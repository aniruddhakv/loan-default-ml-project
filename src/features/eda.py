"""
EDA visualisations — saved as PNG files in reports/figures/.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.config.config import TARGET_COLUMN
from src.utils.logger  import get_logger

log = get_logger("eda")

PLOTS_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


def _resolve_target(df: pd.DataFrame) -> str:
    for col in df.columns:
        if col.lower() == TARGET_COLUMN.lower():
            return col
    raise ValueError(f"Target '{TARGET_COLUMN}' not found in DataFrame.")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] < 2:
        log.warning("Not enough numeric columns for heatmap.")
        return
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
    sns.heatmap(
        num_df.corr(), mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", linewidths=0.5, ax=ax,
    )
    ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=120)
    plt.close()
    log.info("Saved correlation_heatmap.png")


def plot_feature_distributions(df: pd.DataFrame) -> None:
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        return
    n = len(num_cols)
    cols_per_row = 4
    rows = (n + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(rows, cols_per_row, figsize=(cols_per_row * 4, rows * 3))
    axes = np.array(axes).flatten()
    for i, col in enumerate(num_cols):
        axes[i].hist(df[col].dropna(), bins=40, color="#5B8DB8", edgecolor="white")
        axes[i].set_title(col, fontsize=9)
        axes[i].tick_params(labelsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Feature Distributions", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_distributions.png", dpi=120, bbox_inches="tight")
    plt.close()
    log.info("Saved feature_distributions.png")


def plot_target_distribution(df: pd.DataFrame) -> None:
    target = _resolve_target(df)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    counts = df[target].value_counts()
    axes[0].bar(["No Default", "Default"], counts.values,
                color=["#4CAF50", "#F44336"], edgecolor="white")
    axes[0].set_title("Loan Default Counts")
    axes[0].set_ylabel("Count")
    axes[1].pie(counts.values, labels=["No Default", "Default"],
                autopct="%1.1f%%", colors=["#4CAF50", "#F44336"],
                startangle=90)
    axes[1].set_title("Default Rate")
    plt.suptitle("Loan Default Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "target_distribution.png", dpi=120)
    plt.close()
    log.info("Saved target_distribution.png")


def plot_income_vs_loan(df: pd.DataFrame) -> None:
    col_map = {c.lower(): c for c in df.columns}
    income_col = col_map.get("income")
    loan_col   = col_map.get("loanamount") or col_map.get("loan_amount")
    target     = _resolve_target(df)

    if not income_col or not loan_col:
        log.warning("Income or LoanAmount column not found — skipping income_vs_loan plot.")
        return

    sample = df.sample(min(5000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        sample[income_col], sample[loan_col],
        c=sample[target].astype(int), cmap="RdYlGn_r",
        alpha=0.5, edgecolors="none", s=20,
    )
    plt.colorbar(scatter, ax=ax, label="Default (1=Yes)")
    ax.set_xlabel("Income")
    ax.set_ylabel("Loan Amount")
    ax.set_title("Income vs Loan Amount (coloured by default)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "income_vs_loan_amount.png", dpi=120)
    plt.close()
    log.info("Saved income_vs_loan_amount.png")


def plot_feature_importance(feature_names: list, importances: np.ndarray,
                             model_name: str = "Model") -> None:
    if len(feature_names) != len(importances):
        return
    top_n = 20
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [feature_names[i] for i in idx][::-1],
        importances[idx][::-1],
        color="#5B8DB8",
    )
    ax.set_title(f"Top-{top_n} Feature Importances — {model_name}", fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=120)
    plt.close()
    log.info("Saved feature_importance.png")


def run_full_eda(df: pd.DataFrame,
                 feature_names: list | None = None,
                 importances:   np.ndarray | None = None,
                 model_name:    str = "Best Model") -> None:
    log.info("Running full EDA …")
    plot_correlation_heatmap(df)
    plot_feature_distributions(df)
    plot_target_distribution(df)
    plot_income_vs_loan(df)
    if feature_names is not None and importances is not None:
        plot_feature_importance(feature_names, importances, model_name)
    log.info("EDA complete. Plots saved to %s", PLOTS_DIR)
