"""
Unzip Loan_default.csv.zip and place the CSV in data/raw/.
"""
import zipfile
import shutil
from pathlib import Path

from src.config.config import ZIP_PATH, RAW_DATA_DIR, RAW_CSV_PATH
from src.utils.logger import get_logger

log = get_logger("unzip_dataset")


def unzip_dataset(zip_path: Path = ZIP_PATH,
                  dest_dir: Path = RAW_DATA_DIR) -> Path:
    """
    Extract the zip archive and move the CSV to dest_dir.
    Returns the path to the extracted CSV.
    """
    zip_path = Path(zip_path)
    dest_dir = Path(dest_dir)

    if not zip_path.exists():
        raise FileNotFoundError(
            f"ZIP file not found: {zip_path}\n"
            "Please place Loan_default.csv.zip in the project root."
        )

    if RAW_CSV_PATH.exists():
        log.info("CSV already extracted at %s — skipping unzip.", RAW_CSV_PATH)
        return RAW_CSV_PATH

    log.info("Extracting %s …", zip_path.name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
        extracted = [f for f in zf.namelist() if f.lower().endswith(".csv")]

    if not extracted:
        raise RuntimeError("No CSV file found inside the ZIP archive.")

    extracted_path = dest_dir / extracted[0]

    # Rename to canonical name if necessary
    if extracted_path != RAW_CSV_PATH:
        shutil.move(str(extracted_path), str(RAW_CSV_PATH))
        log.info("Renamed → %s", RAW_CSV_PATH.name)

    log.info("Dataset ready at: %s", RAW_CSV_PATH)
    return RAW_CSV_PATH


if __name__ == "__main__":
    unzip_dataset()
