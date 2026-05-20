"""Application logging to logs/app.log with timestamps and levels."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config import LOG_DIR

LOG_FILE = LOG_DIR / "app.log"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the pdf_rag logger tree once per process."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    from config import ensure_project_dirs

    ensure_project_dirs()

    root = logging.getLogger("pdf_rag")
    root.setLevel(level)
    root.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger under the pdf_rag namespace."""
    setup_logging()
    return logging.getLogger(f"pdf_rag.{name}")
