"""
Load raw CSV into a pandas DataFrame.
"""
import pandas as pd
from pathlib import Path

from src.config.config import RAW_CSV_PATH
from src.utils.logger import get_logger

log = get_logger("load_data")


def load_data(csv_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Read the raw CSV and return a DataFrame."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found at {csv_path}. Run unzip_dataset first."
        )

    log.info("Loading data from %s …", csv_path.name)
    df = pd.read_csv(csv_path)
    log.info("Loaded %d rows × %d columns.", *df.shape)
    log.info("Columns: %s", df.columns.tolist())
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
