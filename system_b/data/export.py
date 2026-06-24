"""Export cleaned System B datasets to CSV (for sharing, BI, or model training)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from system_b.data.repository import VehicleDataset

logger = logging.getLogger(__name__)


def export_datasets(dataset: VehicleDataset, out_dir: str | Path) -> dict[str, str]:
    """Write the cleaned vehicles / service / usage tables to CSV files.

    Args:
        dataset: A loaded :class:`VehicleDataset`.
        out_dir: Destination directory (created if missing).

    Returns:
        A mapping of logical name -> written file path.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {
        "vehicles_clean": dataset.vehicles,
        "usage_logs_clean": dataset.usage,
    }
    written: dict[str, str] = {}
    for name, df in frames.items():
        path = out / f"{name}.csv"
        df.to_csv(path, index=False)
        written[name] = str(path)
        logger.info("Exported %d rows -> %s", len(df), path)
    return written


def export_frame(df: pd.DataFrame, path: str | Path) -> str:
    """Write a single DataFrame to CSV, creating parent dirs; return the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    logger.info("Exported %d rows -> %s", len(df), p)
    return str(p)
