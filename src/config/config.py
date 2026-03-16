"""
Central configuration for the Loan Default Risk ML project.
All paths, model parameters, and runtime settings live here.
"""
import os
from pathlib import Path

# ── Root directories ────────────────────────────────────────────────────────
ROOT_DIR       = Path(__file__).resolve().parents[2]
DATA_DIR       = ROOT_DIR / "data"
RAW_DATA_DIR   = DATA_DIR / "raw"
PROC_DATA_DIR  = DATA_DIR / "processed"
MODELS_DIR     = ROOT_DIR / "models"
NOTEBOOKS_DIR  = ROOT_DIR / "notebooks"
LOGS_DIR       = ROOT_DIR / "logs"

# ── Dataset ─────────────────────────────────────────────────────────────────
ZIP_FILENAME   = "Loan_default.csv.zip"
CSV_FILENAME   = "Loan_default.csv"
ZIP_PATH       = ROOT_DIR / ZIP_FILENAME
RAW_CSV_PATH   = RAW_DATA_DIR / CSV_FILENAME
PROC_CSV_PATH  = PROC_DATA_DIR / "loan_processed.csv"

# ── Target column ────────────────────────────────────────────────────────────
TARGET_COLUMN  = "Default"

# ── Model artefacts ──────────────────────────────────────────────────────────
BEST_MODEL_PATH    = MODELS_DIR / "best_model.pkl"
PREPROCESSOR_PATH  = MODELS_DIR / "preprocessor.pkl"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.pkl"

# ── Train / test split ───────────────────────────────────────────────────────
TEST_SIZE      = 0.20
RANDOM_STATE   = 42

# ── Model hyper-parameters ───────────────────────────────────────────────────
MODEL_PARAMS = {
    "LogisticRegression": {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
    },
    "DecisionTree": {
        "max_depth": 8,
        "random_state": RANDOM_STATE,
    },
    "RandomForest": {
        "n_estimators": 200,
        "max_depth": 10,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "GradientBoosting": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 4,
        "subsample": 0.8,
        "random_state": RANDOM_STATE,
    },
    "XGBoost": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 5,
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
    },
}

# ── FastAPI ───────────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))

# ── Ensure required directories exist at import time ─────────────────────────
for _d in [RAW_DATA_DIR, PROC_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
