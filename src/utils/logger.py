"""
Centralised logging configuration.
Import get_logger() from here in every module.
"""
import logging
import sys
from pathlib import Path
from src.config.config import LOGS_DIR

_FMT  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger that writes to stdout and to logs/<name>.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger                    # already configured

    logger.setLevel(level)
    formatter = logging.Formatter(_FMT, datefmt=_DATE)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    log_file = LOGS_DIR / f"{name}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger
