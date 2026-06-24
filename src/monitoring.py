"""Structured logging, health checks, and monitoring utilities.

Usage:
    from src.monitoring import get_logger, track_prediction
    logger = get_logger(__name__)
    logger.info("Prediction made", extra={"corridor": "orr", "volume": 5200})
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import yaml

# ------------------------------------------------------------------ #
# Structured JSON logging
# ------------------------------------------------------------------ #


class JsonFormatter(logging.Formatter):
    """Format log records as JSON lines for machine parsing."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra"):
            log_entry["extra"] = record.extra
        if record.exc_info and record.exc_info[0]:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, default=str)


def setup_logging(*, level: str = "INFO", json_output: bool = True, log_file: str | None = None) -> None:
    """Configure root logger with structured output.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        json_output: If True, output JSON lines. If False, standard format.
        log_file: Optional file path; otherwise stdout.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler: logging.Handler
    if log_file:
        handler = logging.FileHandler(log_file)
    else:
        handler = logging.StreamHandler(sys.stdout)

    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

    root.handlers.clear()
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Get a logger with structured extra-data support."""
    return logging.getLogger(name)


# ------------------------------------------------------------------ #
# Prediction tracking
# ------------------------------------------------------------------ #

_PREDICTION_LOG: list[dict[str, Any]] = []


def track_prediction(
    model_name: str,
    features: dict[str, float],
    prediction: float,
    latency_ms: float,
    ground_truth: float | None = None,
) -> None:
    """Record a prediction event for monitoring and drift analysis.

    Args:
        model_name: e.g. ``"traffic_xgb"``
        features: Input feature dict
        prediction: Model output
        latency_ms: Inference time in milliseconds
        ground_truth: Actual observed value (optional, filled later)
    """
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "features": features,
        "prediction": float(prediction),
        "latency_ms": round(latency_ms, 2),
        "ground_truth": ground_truth,
    }
    _PREDICTION_LOG.append(event)
    get_logger("prediction").info("Prediction recorded", extra={"event": event})


def get_prediction_log(n_last: int = 100) -> list[dict[str, Any]]:
    """Return the last ``n_last`` prediction events."""
    return _PREDICTION_LOG[-n_last:]


def save_prediction_log(path: str | Path) -> None:
    """Persist prediction log to JSON."""
    Path(path).write_text(json.dumps(_PREDICTION_LOG, indent=2, default=str), encoding="utf-8")


# ------------------------------------------------------------------ #
# Performance tracking decorator
# ------------------------------------------------------------------ #


def timed(threshold_ms: float = 1000.0) -> Callable:
    """Decorator: log execution time; warn if above threshold.

    Args:
        threshold_ms: Warning threshold in milliseconds.
    """

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
                return result
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000
                logger = get_logger(fn.__module__)
                if elapsed_ms > threshold_ms:
                    logger.warning(
                        "Slow call: %s took %.0fms (threshold: %.0fms)",
                        fn.__name__, elapsed_ms, threshold_ms,
                        extra={"function": fn.__name__, "elapsed_ms": round(elapsed_ms, 2)},
                    )
                else:
                    logger.debug("%s took %.0fms", fn.__name__, elapsed_ms)
        return wrapper

    return decorator


# ------------------------------------------------------------------ #
# Configuration validation
# ------------------------------------------------------------------ #


def validate_config(config_path: str | Path) -> list[str]:
    """Validate config file for common issues. Returns list of warnings."""
    warnings: list[str] = []
    path = Path(config_path)
    if not path.exists():
        warnings.append(f"Config file not found: {path}")
        return warnings

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.append(f"Config parse error: {exc}")
        return warnings

    if not isinstance(raw, dict):
        warnings.append("Config root is not a mapping")
        return warnings

    if "city" not in raw:
        warnings.append("Missing 'city' section")
    if "corridors" not in raw or not raw.get("corridors"):
        warnings.append("No corridors defined")
    if "models" not in raw:
        warnings.append("Missing 'models' section")
    if "endpoints" not in raw:
        warnings.append("Missing 'endpoints' section")
    else:
        endpoints = raw["endpoints"]
        if "open_meteo_current" not in endpoints:
            warnings.append("Missing open_meteo_current endpoint")
        if "mappls_route_eta" not in endpoints:
            warnings.append("Missing mappls_route_eta endpoint")

    return warnings


# ------------------------------------------------------------------ #
# System info
# ------------------------------------------------------------------ #


def system_info() -> dict[str, object]:
    """Return system information for diagnostics."""
    import platform
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
