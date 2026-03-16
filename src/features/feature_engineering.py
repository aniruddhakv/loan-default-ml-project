"""
Feature engineering layer (executed before the ColumnTransformer).
Adds domain-relevant derived features.
"""
import pandas as pd
import numpy as np

from src.utils.logger import get_logger

log = get_logger("feature_engineering")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-relevant derived features.
    Operates on the raw (string-normalised) DataFrame.
    All new columns are prefixed with 'fe_' to avoid name collisions.
    """
    df = df.copy()

    # ── Detect canonical column names (case-insensitive lookup) ──────────
    col_map = {c.lower(): c for c in df.columns}

    def _col(name: str):
        return col_map.get(name.lower())

    income_col      = _col("income")
    loan_amount_col = _col("loanamount") or _col("loan_amount")
    age_col         = _col("age")
    credit_col      = _col("creditscore") or _col("credit_score")
    employment_col  = _col("monthsemployed") or _col("months_employed")
    debt_col        = _col("debttoincome") or _col("debt_to_income") or _col("dti")
    assets_col      = _col("assets") or _col("totalassets")
    interest_col    = _col("interestrate") or _col("interest_rate")
    loan_term_col   = _col("loanterm") or _col("loan_term")

    # Debt-to-Income ratio
    if income_col and loan_amount_col:
        income = df[income_col].replace(0, np.nan)
        df["fe_loan_to_income"] = df[loan_amount_col] / income

    # Monthly payment estimate
    if loan_amount_col and loan_term_col and interest_col:
        r = df[interest_col] / 100 / 12
        n = df[loan_term_col]
        principal = df[loan_amount_col]
        # annuity formula, guard division-by-zero
        df["fe_monthly_payment"] = np.where(
            r == 0,
            principal / n,
            principal * r * (1 + r) ** n / ((1 + r) ** n - 1),
        )
        if income_col:
            monthly_income = df[income_col] / 12
            df["fe_payment_to_income"] = df["fe_monthly_payment"] / monthly_income.replace(0, np.nan)

    # Net assets after loan
    if assets_col and loan_amount_col:
        df["fe_net_assets"] = df[assets_col] - df[loan_amount_col]

    # Credit risk band (0 = bad, 1 = fair, 2 = good, 3 = excellent)
    if credit_col:
        df["fe_credit_band"] = pd.cut(
            df[credit_col],
            bins=[0, 580, 670, 740, 850, float("inf")],
            labels=[0, 1, 2, 3, 4],
        ).astype(float)

    # Age group
    if age_col:
        df["fe_age_group"] = pd.cut(
            df[age_col],
            bins=[0, 25, 35, 50, 65, float("inf")],
            labels=[0, 1, 2, 3, 4],
        ).astype(float)

    # Employment stability (years)
    if employment_col:
        df["fe_employment_years"] = df[employment_col] / 12

    added = [c for c in df.columns if c.startswith("fe_")]
    if added:
        log.info("Added %d engineered features: %s", len(added), added)
    else:
        log.info("No derived features added (column names not matched).")

    return df
