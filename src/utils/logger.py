"""
logger.py — Centralised logging utility.

Responsibilities:
  - Write logs to both console (stdout) and a log file simultaneously
  - Format epoch metrics into a clean readable table row
  - Provide a single Logger instance used across all other classes
  - Never use print() anywhere else in the project — always use Logger
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from datetime import datetime


class Logger:
    """
    Thin wrapper around Python's logging module.

    Writes to:
      - Console  : INFO level and above, coloured prefix
      - Log file : DEBUG level and above (full trace)

    Example:
        logger = Logger(log_file="logs/training.log")
        logger.info("Training started")
        logger.log_metrics(epoch=1, metrics={"loss": 0.45, "acc": 0.82})
    """

    # Column header printed once before the first epoch metrics row
    METRICS_HEADER = (
        f"{'Epoch':<8}{'Train Loss':<14}{'Train Acc':<14}"
        f"{'Val Loss':<14}{'Val Acc':<12}{'Time (s)'}"
    )
    METRICS_DIVIDER = "-" * 68

    def __init__(self, log_file: str | Path, name: str = "rnn_classifier"):
        """
        Args:
            log_file : Path to the .log file (created if it doesn't exist).
            name     : Logger name (shows up in log records).
        """
        self._header_printed = False
        self._logger = logging.getLogger(name)
        self._logger.setLevel(logging.DEBUG)

        # Avoid adding duplicate handlers on re-instantiation
        if self._logger.handlers:
            self._logger.handlers.clear()

        # ── Console handler ───────────────────────────────────────
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(
            logging.Formatter("[%(levelname)s] %(message)s")
        )

        # ── File handler ──────────────────────────────────────────
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )

        self._logger.addHandler(console_handler)
        self._logger.addHandler(file_handler)

        self.info(f"Logger initialised → log file: {log_path.resolve()}")

    # ── Core log methods ──────────────────────────────────────────
    def info(self, msg: str) -> None:
        """Log an informational message."""
        self._logger.info(msg)

    def warning(self, msg: str) -> None:
        """Log a warning message."""
        self._logger.warning(msg)

    def debug(self, msg: str) -> None:
        """Log a debug message (file only, not shown on console)."""
        self._logger.debug(msg)

    def error(self, msg: str) -> None:
        """Log an error message."""
        self._logger.error(msg)

    # ── Structured logging helpers ────────────────────────────────
    def log_config(self, config_dict: dict) -> None:
        """
        Log all config key-value pairs at startup.

        Args:
            config_dict: Output of Config.to_dict()
        """
        self.info("=" * 50)
        self.info("  Run configuration")
        self.info("=" * 50)
        for key, value in config_dict.items():
            self.info(f"  {key:<25}: {value}")
        self.info("=" * 50)

    def log_metrics(self, epoch: int, metrics: dict, elapsed: float) -> None:
        """
        Log one row of epoch metrics in tabular format.

        Args:
            epoch   : Current epoch number (1-indexed).
            metrics : Dict with keys: train_loss, train_acc, val_loss, val_acc
            elapsed : Time taken for the epoch in seconds.

        Example output:
            Epoch   Train Loss    Train Acc     Val Loss      Val Acc     Time (s)
            --------------------------------------------------------------------
            1       0.4821        0.7703        0.3912        0.8301      42.3
        """
        if not self._header_printed:
            self.info(self.METRICS_HEADER)
            self.info(self.METRICS_DIVIDER)
            self._header_printed = True

        row = (
            f"{epoch:<8}"
            f"{metrics.get('train_loss', 0):<14.4f}"
            f"{metrics.get('train_acc',  0):<14.4f}"
            f"{metrics.get('val_loss',   0):<14.4f}"
            f"{metrics.get('val_acc',    0):<12.4f}"
            f"{elapsed:.1f}"
        )
        self.info(row)

    def log_best_model(self, epoch: int, val_acc: float, path: str | Path) -> None:
        """Log when a new best checkpoint is saved."""
        self.info(f"  ✓ New best model at epoch {epoch} "
                  f"(val_acc={val_acc:.4f}) → saved to {path}")

    def log_training_complete(self, best_val_acc: float) -> None:
        """Log a summary line at the end of training."""
        self.info(self.METRICS_DIVIDER)
        self.info(f"Training complete. Best val accuracy: {best_val_acc:.4f}")
        self.info(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
