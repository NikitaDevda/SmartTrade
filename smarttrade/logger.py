"""Logging setup used across the project."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from smarttrade.config import load_settings

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger. Safe to call many times with the same name."""
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if get_logger is called repeatedly
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_file = load_settings().logs_dir / "smarttrade.log"
    file_handler = RotatingFileHandler(
        log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger