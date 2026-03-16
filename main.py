"""
Project root entry-point.

Usage:
    python main.py              # run training pipeline
    python main.py --train      # same as above
    python main.py --api        # start FastAPI server
    python main.py --ui         # start Streamlit app
"""
import sys
import argparse
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(description="Loan Default Risk ML System")
    group  = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", help="Run training pipeline")
    group.add_argument("--api",   action="store_true", help="Start FastAPI server")
    group.add_argument("--ui",    action="store_true", help="Launch Streamlit UI")
    args = parser.parse_args()

    if args.api:
        import uvicorn
        from src.config.config import API_HOST, API_PORT
        uvicorn.run("api.main:app", host=API_HOST, port=API_PORT, reload=True)
    elif args.ui:
        import subprocess
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"])
    else:
        # Default: train
        from src.pipelines.training_pipeline import run_pipeline
        run_pipeline()


if __name__ == "__main__":
    main()
