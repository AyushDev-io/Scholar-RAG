"""Structured logging configuration for ScholarRAG."""
import logging
import json
import time
from typing import Any, Dict, Optional
from pathlib import Path
from configs.config import get_settings


class StructuredJsonFormatter(logging.Formatter):
    """Custom JSON formatter for structured machine-readable logs."""
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Add custom structured attributes if present
        for key in [
            "operation",
            "arxiv_id",
            "status",
            "num_pages",
            "num_chunks",
            "error",
            "embedding_duration_s",
            "retrieval_duration_s",
            "generation_duration_s",
            "duration_s",
            "extra_info"
        ]:
            val = getattr(record, key, None)
            if val is not None:
                log_obj[key] = val

        return json.dumps(log_obj)


def setup_logger(name: str = "scholar_rag") -> logging.Logger:
    """Configures and returns a root/module logger."""
    settings = get_settings()
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    level_str = settings.logging.level.upper()
    level = getattr(logging, level_str, logging.INFO)
    logger.setLevel(level)

    log_file_path = settings.logging.get_log_file()
    log_file_path.parent.mkdir(parents=True, exist_ok=True)

    # File handler with JSON formatting
    file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(StructuredJsonFormatter())
    logger.addHandler(file_handler)

    # Console handler with human-readable formatting
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    logger.propagate = False
    return logger


class OperationTimer:
    """Context manager to measure and log operation duration."""
    def __init__(self, logger: logging.Logger, operation: str, arxiv_id: Optional[str] = None):
        self.logger = logger
        self.operation = operation
        self.arxiv_id = arxiv_id
        self.start_time: float = 0.0
        self.duration: float = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.duration = time.perf_counter() - self.start_time
        status = "failed" if exc_type else "success"
        err_msg = str(exc_val) if exc_val else None

        extra = {
            "operation": self.operation,
            "status": status,
            "duration_s": round(self.duration, 4),
        }
        if self.arxiv_id:
            extra["arxiv_id"] = self.arxiv_id
        if err_msg:
            extra["error"] = err_msg

        if exc_type:
            self.logger.error(
                f"Operation '{self.operation}' failed after {self.duration:.3f}s: {err_msg}",
                extra=extra
            )
        else:
            self.logger.info(
                f"Operation '{self.operation}' completed in {self.duration:.3f}s",
                extra=extra
            )

