"""One-call structured logging setup."""
from __future__ import annotations

import logging
from pathlib import Path

try:
    from pythonjsonlogger import jsonlogger  # type: ignore
except ImportError:
    jsonlogger = None  # JSON file handler optional


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    # Prevent duplicate handlers if called twice
    for h in list(root.handlers):
        root.removeHandler(h)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)8s] %(name)s -- %(message)s"
    ))
    root.addHandler(console)

    if log_file and jsonlogger:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(jsonlogger.JsonFormatter(
            "%(asctime)s %(name)s %(levelname)s %(message)s"
        ))
        root.addHandler(fh)
