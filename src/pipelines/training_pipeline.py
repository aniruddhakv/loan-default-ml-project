"""
End-to-end training pipeline:
  unzip → load → feature-engineering → preprocess → train → evaluate → save
"""
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.unzip_dataset       import unzip_dataset
from src.data.load_data           import load_data
from src.features.feature_engineering import add_features
from src.features.eda             import run_full_eda
from src.data.preprocess_data     import preprocess
from src.models.train_model       import train_all, build_models
from src.models.evaluate_model    import (
    evaluate_all, select_best_model, save_best_model,
    plot_confusion_matrix, plot_roc_curves, plot_model_comparison,
)
from src.utils.logger import get_logger

log = get_logger("training_pipeline")


def run_pipeline() -> dict:
    """
    Execute the full ML training pipeline.

    Returns
    -------
    summary : dict with keys model_name, results_df, best_clf
    """
    log.info("=" * 60)
    log.info("  LOAN DEFAULT — TRAINING PIPELINE")
    log.info("=" * 60)

    # 1 ── Extract dataset
    log.info("[1/7] Extracting dataset …")
    unzip_dataset()

    # 2 ── Load data
    log.info("[2/7] Loading raw data …")
    df_raw = load_data()

    # 3 ── Feature engineering
    log.info("[3/7] Feature engineering …")
    df = add_features(df_raw)

    # 4 ── EDA (save plots; non-blocking)
    log.info("[4/7] Exploratory Data Analysis …")
    try:
        run_full_eda(df)
    except Exception as exc:
        log.warning("EDA skipped due to error: %s", exc)

    # 5 ── Preprocess
    log.info("[5/7] Preprocessing …")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = preprocess(df)

    # 6 ── Train
    log.info("[6/7] Training models …")
    models  = build_models()
    fitted  = train_all(X_train, y_train, models)

    # 7 ── Evaluate
    log.info("[7/7] Evaluating models …")
    results_df = evaluate_all(fitted, X_test, y_test)
    best_name, best_clf = select_best_model(results_df, fitted)

    # Persist artefacts
    save_best_model(best_clf)
    plot_confusion_matrix(best_clf, X_test, y_test, best_name)
    plot_roc_curves(fitted, X_test, y_test)
    plot_model_comparison(results_df)

    # Feature importance (tree-based models)
    if hasattr(best_clf, "feature_importances_"):
        from src.features.eda import plot_feature_importance
        import numpy as np
        plot_feature_importance(feature_names, best_clf.feature_importances_, best_name)

    log.info("=" * 60)
    log.info("  PIPELINE COMPLETE")
    log.info("  Best model : %s", best_name)
    log.info("  ROC-AUC    : %.4f", results_df.iloc[0]["roc_auc"])
    log.info("=" * 60)

    print("\nModel Leaderboard:")
    print(results_df.to_string(index=False))

    return {
        "best_model_name": best_name,
        "results_df":      results_df,
        "best_clf":        best_clf,
        "feature_names":   feature_names,
    }


if __name__ == "__main__":
    run_pipeline()
