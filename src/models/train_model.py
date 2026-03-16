"""
Train multiple classifiers and return a dict of fitted models.
"""
import numpy as np
import joblib
from pathlib import Path

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier

from src.config.config import MODEL_PARAMS, RANDOM_STATE
from src.utils.logger  import get_logger

log = get_logger("train_model")


def _get_xgboost():
    try:
        from xgboost import XGBClassifier
        params = {k: v for k, v in MODEL_PARAMS["XGBoost"].items()
                  if k != "use_label_encoder"}
        return XGBClassifier(use_label_encoder=False, **params)
    except ImportError:
        log.warning("xgboost not installed — skipping XGBoost model.")
        return None


def build_models() -> dict:
    """Return a dict of {name: unfitted_estimator}."""
    p = MODEL_PARAMS
    models = {
        "LogisticRegression": LogisticRegression(**p["LogisticRegression"]),
        "DecisionTree":       DecisionTreeClassifier(**p["DecisionTree"]),
        "RandomForest":       RandomForestClassifier(**p["RandomForest"]),
        "GradientBoosting":   GradientBoostingClassifier(**p["GradientBoosting"]),
    }
    xgb = _get_xgboost()
    if xgb:
        models["XGBoost"] = xgb
    return models


def train_all(X_train: np.ndarray,
              y_train: np.ndarray,
              models: dict | None = None) -> dict:
    """
    Fit every model in *models* on (X_train, y_train).

    Returns
    -------
    fitted : dict {name: fitted_estimator}
    """
    if models is None:
        models = build_models()

    fitted = {}
    for name, clf in models.items():
        log.info("Training %-22s …", name)
        clf.fit(X_train, y_train)
        fitted[name] = clf
        log.info("  ✓ %s trained.", name)

    return fitted
