"""
Entry-point script: python scripts/run_training.py
"""
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipelines.training_pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline()
