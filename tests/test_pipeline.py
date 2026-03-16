"""
Basic smoke tests for the training pipeline.
Run with:  pytest tests/test_pipeline.py -v
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal synthetic DataFrame that mimics the loan dataset."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "LoanID":         range(n),
        "Age":            np.random.randint(18, 70, n),
        "Income":         np.random.randint(20000, 150000, n),
        "LoanAmount":     np.random.randint(1000, 50000, n),
        "CreditScore":    np.random.randint(300, 850, n),
        "MonthsEmployed": np.random.randint(0, 240, n),
        "NumCreditLines": np.random.randint(0, 10, n),
        "InterestRate":   np.random.uniform(2, 25, n).round(2),
        "LoanTerm":       np.random.choice([12, 24, 36, 48, 60], n),
        "DTIRatio":       np.random.uniform(0.05, 0.9, n).round(2),
        "Education":      np.random.choice(["High School", "Bachelor's", "Master's"], n),
        "EmploymentType": np.random.choice(["Full-time", "Part-time", "Self-employed"], n),
        "MaritalStatus":  np.random.choice(["Single", "Married", "Divorced"], n),
        "HasMortgage":    np.random.choice(["Yes", "No"], n),
        "HasDependents":  np.random.choice(["Yes", "No"], n),
        "LoanPurpose":    np.random.choice(["Auto", "Business", "Education", "Home"], n),
        "HasCoSigner":    np.random.choice(["Yes", "No"], n),
        "Default":        np.random.randint(0, 2, n),
    })


# ── Unit tests ────────────────────────────────────────────────────────────────

def test_feature_engineering(sample_df):
    from src.features.feature_engineering import add_features
    df2 = add_features(sample_df)
    assert df2.shape[0] == sample_df.shape[0], "Row count changed after feature engineering"
    assert df2.shape[1] >= sample_df.shape[1], "Columns should not be removed"


def test_preprocess_shapes(sample_df, tmp_path, monkeypatch):
    from src.features.feature_engineering import add_features
    import src.config.config as cfg

    # Redirect artefact paths to tmp_path
    monkeypatch.setattr(cfg, "PREPROCESSOR_PATH",  tmp_path / "preprocessor.pkl")
    monkeypatch.setattr(cfg, "FEATURE_NAMES_PATH", tmp_path / "feature_names.pkl")
    monkeypatch.setattr(cfg, "PROC_CSV_PATH",      tmp_path / "proc.csv")

    from src.data.preprocess_data import preprocess
    df = add_features(sample_df)
    X_train, X_test, y_train, y_test, _, feature_names = preprocess(df)

    assert X_train.ndim == 2
    assert X_test.ndim  == 2
    assert len(y_train) == len(X_train)
    assert len(y_test)  == len(X_test)
    assert X_train.shape[1] == len(feature_names)


def test_train_and_predict(sample_df, tmp_path, monkeypatch):
    from src.features.feature_engineering import add_features
    import src.config.config as cfg

    monkeypatch.setattr(cfg, "PREPROCESSOR_PATH",  tmp_path / "preprocessor.pkl")
    monkeypatch.setattr(cfg, "FEATURE_NAMES_PATH", tmp_path / "feature_names.pkl")
    monkeypatch.setattr(cfg, "PROC_CSV_PATH",      tmp_path / "proc.csv")
    monkeypatch.setattr(cfg, "BEST_MODEL_PATH",    tmp_path / "best_model.pkl")

    from src.data.preprocess_data import preprocess
    from src.models.train_model   import train_all, build_models
    from src.models.evaluate_model import evaluate_all, select_best_model, save_best_model

    df = add_features(sample_df)
    X_train, X_test, y_train, y_test, _, _ = preprocess(df)

    # Use only fast models for speed
    from sklearn.linear_model import LogisticRegression
    models  = {"LR": LogisticRegression(max_iter=500, random_state=42)}
    fitted  = train_all(X_train, y_train, models)
    results = evaluate_all(fitted, X_test, y_test)

    assert "roc_auc" in results.columns
    assert results.iloc[0]["roc_auc"] > 0.0

    _, best = select_best_model(results, fitted)
    save_best_model(best, tmp_path / "best_model.pkl")

    assert (tmp_path / "best_model.pkl").exists()
