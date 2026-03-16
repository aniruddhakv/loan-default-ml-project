"""
Full preprocessing pipeline:
  • clean column names
  • drop duplicates / high-null columns
  • impute missing values
  • encode categoricals
  • scale numerics
  • return X_train, X_test, y_train, y_test + fitted preprocessor
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.config.config import (
    TARGET_COLUMN, TEST_SIZE, RANDOM_STATE,
    PREPROCESSOR_PATH, FEATURE_NAMES_PATH, PROC_CSV_PATH, MODELS_DIR,
)
from src.utils.logger import get_logger

log = get_logger("preprocess_data")

INPUT_COLS_PATH = MODELS_DIR / "input_columns.pkl"

# ── Column-name mapping for display purposes ─────────────────────────────────
RENAME_MAP: dict = {}   # populated dynamically


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalise column names to snake_case."""
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(r"[\s\-/]+", "_", regex=True)
                  .str.replace(r"[^\w]", "", regex=True)
    )
    return df


def _drop_useless(df: pd.DataFrame, null_thresh: float = 0.6) -> pd.DataFrame:
    """Drop columns with > null_thresh fraction of missing values."""
    before = df.shape[1]
    df = df.dropna(axis=1, thresh=int(len(df) * (1 - null_thresh)))
    df = df.drop_duplicates()
    log.info("Dropped %d high-null columns; %d remaining.", before - df.shape[1], df.shape[1])
    return df


def preprocess(df: pd.DataFrame):
    """
    Full preprocessing.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    preprocessor                     : fitted ColumnTransformer
    feature_names                    : list[str]
    """
    df = _clean_column_names(df.copy())
    df = _drop_useless(df)

    # ── Resolve target column (case-insensitive) ──────────────────────────
    target_col = None
    for col in df.columns:
        if col.lower() == TARGET_COLUMN.lower():
            target_col = col
            break
    if target_col is None:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    # ── Drop ID-like columns ──────────────────────────────────────────────
    id_cols = [c for c in df.columns
               if c.lower() in {"loanid", "loan_id", "id", "customerid", "customer_id"}]
    if id_cols:
        df.drop(columns=id_cols, inplace=True)
        log.info("Dropped ID columns: %s", id_cols)

    # ── Separate target ───────────────────────────────────────────────────
    X = df.drop(columns=[target_col])
    y = df[target_col].copy()

    # Encode target if necessary
    if y.dtype == object:
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), name=target_col)
        log.info("Target encoded: %s", dict(zip(le.classes_, le.transform(le.classes_))))

    log.info("Class distribution:\n%s", y.value_counts())

    # ── Split first so preprocessor is fit only on train ─────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # ── Identify column types ─────────────────────────────────────────────
    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    log.info("Numeric cols  (%d): %s", len(num_cols), num_cols)
    log.info("Categorical cols (%d): %s", len(cat_cols), cat_cols)

    # ── Build ColumnTransformer ───────────────────────────────────────────
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    preprocessor.fit(X_train)

    X_train_t = preprocessor.transform(X_train)
    X_test_t  = preprocessor.transform(X_test)

    # ── Derive feature names ──────────────────────────────────────────────
    feature_names = list(num_cols)
    if cat_cols:
        ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
        feature_names += ohe.get_feature_names_out(cat_cols).tolist()

    log.info("Feature matrix shape: train=%s, test=%s", X_train_t.shape, X_test_t.shape)

    # ── Persist artefacts ─────────────────────────────────────────────────
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    joblib.dump({"num": num_cols, "cat": cat_cols}, INPUT_COLS_PATH)
    log.info("Preprocessor saved → %s", PREPROCESSOR_PATH)

    # Save processed test/train snapshots for notebooks
    pd.DataFrame(X_train_t, columns=feature_names).assign(target=y_train.values).to_csv(
        PROC_CSV_PATH, index=False
    )

    return X_train_t, X_test_t, y_train.values, y_test.values, preprocessor, feature_names
