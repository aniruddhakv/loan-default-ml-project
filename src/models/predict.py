"""
Prediction interface.
Loads the best trained model + preprocessor and returns a risk label.
"""
import re
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from src.config.config import BEST_MODEL_PATH, PREPROCESSOR_PATH, FEATURE_NAMES_PATH, MODELS_DIR
from src.utils.logger  import get_logger

log = get_logger("predict")

INPUT_COLS_PATH = MODELS_DIR / "input_columns.pkl"

_model        = None
_preprocessor = None
_feature_names = None
_input_cols    = None   # {"num": [...], "cat": [...]}


def _load_artefacts():
    global _model, _preprocessor, _feature_names, _input_cols
    if _model is None:
        if not BEST_MODEL_PATH.exists():
            raise FileNotFoundError(
                "No trained model found. Run scripts/run_training.py first."
            )
        _model         = joblib.load(BEST_MODEL_PATH)
        _preprocessor  = joblib.load(PREPROCESSOR_PATH)
        _feature_names = joblib.load(FEATURE_NAMES_PATH)
        _input_cols    = joblib.load(INPUT_COLS_PATH) if INPUT_COLS_PATH.exists() else None
        log.info("Model & preprocessor loaded.")


def _normalise_keys(features: dict) -> dict:
    """Apply the same column-name normalisation used during training."""
    result = {}
    for k, v in features.items():
        key = k.strip().lower()
        key = re.sub(r"[\s\-/]+", "_", key)
        key = re.sub(r"[^\w]", "", key)
        result[key] = v
    return result


def predict_default(input_features: dict) -> dict:
    """
    Predict loan default risk.

    Parameters
    ----------
    input_features : dict  — raw feature values (column names match training data)

    Returns
    -------
    {
        "prediction":   "High Risk" | "Low Risk",
        "probability":  float   (probability of default),
        "risk_score":   int     (0-100),
    }
    """
    _load_artefacts()

    # 1. Normalise column names to match training
    normalised = _normalise_keys(input_features)
    df = pd.DataFrame([normalised])

    # 2. Apply feature engineering to derive fe_* columns
    try:
        from src.features.feature_engineering import add_features
        df = add_features(df)
    except Exception as exc:
        log.warning("Feature engineering skipped: %s", exc)

    # 3. Pad any missing input columns the preprocessor expects with NaN
    if _input_cols:
        all_expected = _input_cols["num"] + _input_cols["cat"]
        for col in all_expected:
            if col not in df.columns:
                df[col] = np.nan

    # 4. Transform and predict
    X = _preprocessor.transform(df)

    proba = (
        _model.predict_proba(X)[0][1]
        if hasattr(_model, "predict_proba")
        else float(_model.predict(X)[0])
    )
    label = "High Risk" if proba >= 0.5 else "Low Risk"

    return {
        "prediction":  label,
        "probability": round(float(proba), 4),
        "risk_score":  int(round(proba * 100)),
    }


def predict_batch(records: list[dict]) -> list[dict]:
    """Predict a list of records."""
    return [predict_default(r) for r in records]
