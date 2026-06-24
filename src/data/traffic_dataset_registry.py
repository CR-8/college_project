"""Traffic dataset registry — discover, download, and adapt Kaggle traffic datasets.

Supports automatic detection of Kaggle credentials, dataset download via
kagglehub, schema mapping to canonical features, and graceful fallback to
synthetic data.

Usage:
    registry = TrafficDatasetRegistry()
    df, source_name = registry.load()
    # df has TRAFFIC_FEATURES + [TRAFFIC_TARGET] columns
    # source_name is "REAL_DATA:METR-LA" or "SYNTHETIC_FALLBACK"
"""

from IPython.core import async_helpers
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.twin.features import TRAFFIC_FEATURES, TRAFFIC_TARGET

logger = logging.getLogger(__name__)

SOURCE_TAG_REAL = "REAL_DATA"
SOURCE_TAG_FALLBACK = "SYNTHETIC_FALLBACK"


@dataclass
class TrafficSource:
    """Definition of one Kaggle traffic dataset that can be adapted."""

    name: str
    kaggle_owner: str
    kaggle_dataset: str
    filename: str  # which CSV inside the downloaded folder
    column_map: dict[str, str]  # canonical -> actual column name in CSV
    target_column: str  # actual column name for volume
    delimiter: str = ","
    encoding: str = "utf-8"
    description: str = ""
    date_column: str | None = None  # if present, parsed for time features
    date_format: str | None = None  # optional strftime format
    extra_parsers: list[Callable[[pd.DataFrame], pd.DataFrame]] = field(default_factory=list)
    sample_limit: int | None = None  # cap rows for testing


# ------------------------------------------------------------------ #
# Source-specific parsers (fill canonical features missing from raw CSVs)
# Must be defined before TRAFFIC_SOURCES (used as default values).
# ------------------------------------------------------------------ #


def _fill_missing_features_metr_la(df: pd.DataFrame) -> pd.DataFrame:
    if "free_flow_speed_kmh" not in df.columns or df["free_flow_speed_kmh"].isna().all():
        df["free_flow_speed_kmh"] = 105.0
    if "length_km" not in df.columns or df["length_km"].isna().all():
        df["length_km"] = 1.0
    if "capacity_vph" not in df.columns or df["capacity_vph"].isna().all():
        df["capacity_vph"] = 2000.0
    return df


def _fill_missing_features_metro(df: pd.DataFrame) -> pd.DataFrame:
    if "temperature_c" in df.columns and df["temperature_c"].max() > 100:
        df["temperature_c"] = df["temperature_c"] - 273.15  # Kelvin -> Celsius
    if "wind_speed_kmh" not in df.columns:
        df["wind_speed_kmh"] = 10.0
    if "free_flow_speed_kmh" not in df.columns:
        df["free_flow_speed_kmh"] = 105.0
    if "length_km" not in df.columns:
        df["length_km"] = 1.0
    if "capacity_vph" not in df.columns:
        df["capacity_vph"] = 2400.0
    return df


def _fill_missing_features_fedesoriano(df: pd.DataFrame) -> pd.DataFrame:
    if "wind_speed_kmh" not in df.columns:
        df["wind_speed_kmh"] = 8.0
    if "free_flow_speed_kmh" not in df.columns:
        df["free_flow_speed_kmh"] = 90.0
    if "length_km" not in df.columns:
        df["length_km"] = 5.0
    if "capacity_vph" not in df.columns:
        df["capacity_vph"] = 5000.0
    return df


def _fill_missing_features_bangalore(df: pd.DataFrame) -> pd.DataFrame:
    if "temperature_c" not in df.columns:
        df["temperature_c"] = 27.0
    if "precipitation_mm" not in df.columns:
        df["precipitation_mm"] = 0.0
    if "wind_speed_kmh" not in df.columns:
        df["wind_speed_kmh"] = 8.0
    if "free_flow_speed_kmh" not in df.columns:
        df["free_flow_speed_kmh"] = 40.0
    if "length_km" not in df.columns:
        df["length_km"] = 8.0
    if "capacity_vph" not in df.columns:
        df["capacity_vph"] = 7000.0
    if "day_of_week" not in df.columns:
        df["day_of_week"] = 0.0
    return df


# Known traffic datasets on Kaggle, ordered by preference.
TRAFFIC_SOURCES: list[TrafficSource] = [
    TrafficSource(
        name="METR-LA",
        kaggle_owner="annnnguyen",
        kaggle_dataset="metr-la-dataset",
        filename="traffic.csv",
        column_map={
            "hour": "hour",
            "temperature_c": "temperature",
            "precipitation_mm": "precipitation",
            "wind_speed_kmh": "wind_speed",
            "volume_vph": "traffic_volume",
            "capacity_vph": "capacity",
        },
        target_column="traffic_volume",
        description="Los Angeles highway traffic from loop detectors (4 months, 207 sensors)",
        date_column="timestamp",
        extra_parsers=[_fill_missing_features_metr_la],
    ),
    TrafficSource(
        name="Traffic Volume Dataset",
        kaggle_owner="anshtanwar",
        kaggle_dataset="metro-interstate-traffic-volume",
        filename="Metro_Interstate_Traffic_Volume.csv",
        column_map={
            "hour": "hour",
            "day_of_week": "day_of_week",
            "temperature_c": "temp",
            "precipitation_mm": "rain_1h",
            "volume_vph": "traffic_volume",
        },
        target_column="traffic_volume",
        description="Hourly traffic volume on I-94 westbound, Minneapolis-St Paul",
        date_column="date_time",
        date_format="%d-%m-%Y %H:%M",
        extra_parsers=[_fill_missing_features_metro],
    ),
    TrafficSource(
        name="Traffic Prediction Dataset",
        kaggle_owner="fedesoriano",
        kaggle_dataset="traffic-prediction-dataset",
        filename="traffic.csv",
        column_map={
            "volume_vph": "Vehicles",
            "hour": "Hour",
        },
        target_column="Vehicles",
        description="Hourly vehicle counts at 4 junctions (48k rows)",
        date_column="DateTime",
        delimiter=",",
        extra_parsers=[_fill_missing_features_fedesoriano],
    ),
    TrafficSource(
        name="India Traffic Dataset",
        kaggle_owner="preethamgouda",
        kaggle_dataset="banglore-city-traffic-dataset",
        filename="Banglore_traffic_Dataset.csv",
        column_map={
            "volume_vph": "Traffic Volume",
            "wind_speed_kmh": "Average Speed",
            "capacity_vph": "Road Capacity Utilization",
        },
        target_column="Traffic Volume",
        description="Bangalore city traffic with speed, capacity, and congestion (8.9k rows)",
        date_column="Date",
        delimiter=",",
        extra_parsers=[_fill_missing_features_bangalore],
    ),
]


class TrafficDatasetRegistry:
    """Discover, download, and adapt real traffic datasets via KaggleHub.

    Tries each source in priority order. First successful load wins.
    If all real sources fail, returns synthetic data.
    """

    def __init__(self, kagglehub_available: bool | None = None) -> None:
        self._kagglehub = None
        if kagglehub_available is None:
            kagglehub_available = _kagglehub_available()
        if kagglehub_available:
            import kagglehub
            self._kagglehub = kagglehub

    @property
    def has_real_data_capability(self) -> bool:
        return self._kagglehub is not None

    def load(
        self,
        *,
        synthetic_fallback: bool = True,
        synthetic_rows: int = 20000,
        seed: int = 42,
    ) -> tuple[pd.DataFrame, str]:
        """Load the best available traffic dataset.

        Returns:
            (DataFrame with TRAFFIC_FEATURES + [TRAFFIC_TARGET], source_label)
            where source_label is "REAL_DATA:<name>" or "SYNTHETIC_FALLBACK".
        """
        if not self.has_real_data_capability:
            logger.warning("KaggleHub not available (install with: pip install kagglehub)")
            return self._fallback(synthetic_rows, seed)

        for source in TRAFFIC_SOURCES:
            try:
                result = self._try_source(source)
                if result is not None:
                    df, label = result
                    logger.info("Loaded %d rows from %s (%s)", len(df), source.name, label)
                    return df, label
            except Exception as exc:
                logger.warning("Source %s failed: %s", source.name, exc)
                continue

        if synthetic_fallback:
            return self._fallback(synthetic_rows, seed)
        raise RuntimeError("No traffic data sources available and synthetic fallback disabled")

    def _try_source(self, source: TrafficSource) -> tuple[pd.DataFrame, str] | None:
        """Download a Kaggle dataset, adapt to canonical schema, return (df, label)."""
        assert self._kagglehub is not None
        logger.info("Attempting Kaggle dataset: %s/%s", source.kaggle_owner, source.kaggle_dataset)
        path = self._kagglehub.dataset_download(f"{source.kaggle_owner}/{source.kaggle_dataset}")
        path_obj = Path(path)
        csv_path = path_obj / source.filename
        if not csv_path.exists():
            # Some datasets have nested directories
            alt = _find_csv(path_obj, source.filename)
            if alt is None:
                logger.warning("File %s not found in %s", source.filename, path_obj)
                return None
            csv_path = alt

        raw = pd.read_csv(csv_path, delimiter=source.delimiter, encoding=source.encoding, low_memory=False)
        if source.sample_limit and len(raw) > source.sample_limit:
            raw = raw.sample(n=source.sample_limit, random_state=42)

        logger.info("Raw %s: %d rows, cols: %s", source.name, len(raw), list(raw.columns)[:10])
        return self._adapt(source, raw)

    def _adapt(self, source: TrafficSource, raw: pd.DataFrame) -> tuple[pd.DataFrame, str] | None:
        """Map source columns to canonical features, return adapted DataFrame or None."""
        df = pd.DataFrame(index=raw.index)

        # --- Temporal features ---
        if source.date_column and source.date_column in raw.columns:
            ts = pd.to_datetime(raw[source.date_column], errors="coerce", format=source.date_format)
            df["hour"] = ts.dt.hour.fillna(12).astype(float)
            df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(float)
        else:
            hour_col = _resolve(source, raw, "hour")
            dow_col = _resolve(source, raw, "day_of_week")
            df["hour"] = _safe_num(raw, hour_col, 12.0)
            df["day_of_week"] = _safe_num(raw, dow_col, 0.0)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)

        # --- Weather features ---
        temp_col = _resolve(source, raw, "temperature_c")
        precip_col = _resolve(source, raw, "precipitation_mm")
        wind_col = _resolve(source, raw, "wind_speed_kmh")
        df["temperature_c"] = _safe_num(raw, temp_col, 27.0)
        df["precipitation_mm"] = _safe_num(raw, precip_col, 0.0).clip(0)
        df["wind_speed_kmh"] = _safe_num(raw, wind_col, 8.0).clip(0)

        # --- Road features ---
        ffs_col = _resolve(source, raw, "free_flow_speed_kmh")
        len_col = _resolve(source, raw, "length_km")
        cap_col = _resolve(source, raw, "capacity_vph")
        df["free_flow_speed_kmh"] = _safe_num(raw, ffs_col, 40.0).clip(10, 120)
        df["length_km"] = _safe_num(raw, len_col, 8.0).clip(0.1)
        df["capacity_vph"] = _safe_num(raw, cap_col, 7000.0).clip(100, 20000)

        # --- Target ---
        target_col = _resolve(source, raw, "volume_vph")
        if target_col is None:
            # Try the explicit target_column from source definition
            if source.target_column in raw.columns:
                df[TRAFFIC_TARGET] = pd.to_numeric(raw[source.target_column], errors="coerce")
            else:
                logger.warning("No target column found for %s", source.name)
                return None
        else:
            df[TRAFFIC_TARGET] = pd.to_numeric(raw[target_col], errors="coerce")

        # --- Apply extra parsers ---
        for parser in source.extra_parsers:
            df = parser(df)

        # --- Validate ---
        df = df.dropna(subset=[TRAFFIC_TARGET])
        if len(df) < 50:
            logger.warning("Too few rows (%d) from %s", len(df), source.name)
            return None

        # Ensure all canonical columns exist
        for col in TRAFFIC_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

        label = f"{SOURCE_TAG_REAL}:{source.name}"
        logger.info("Adapted %d rows from %s", len(df), source.name)
        return df[TRAFFIC_FEATURES + [TRAFFIC_TARGET]], label

    @staticmethod
    def _fallback(n: int, seed: int) -> tuple[pd.DataFrame, str]:
        from src.data.dataset_adapter import DatasetAdapter
        logger.warning("Using SYNTHETIC traffic data (no real dataset available)")
        df = DatasetAdapter._synthesize_traffic(n, seed)
        return df, SOURCE_TAG_FALLBACK


# ------------------------------------------------------------------ #
# Internal helpers
# ------------------------------------------------------------------ #


def _resolve(source: TrafficSource, raw: pd.DataFrame, canonical: str) -> str | None:
    """Resolve a canonical feature name to the actual column in the CSV."""
    if canonical in source.column_map:
        alias = source.column_map[canonical]
        if alias in raw.columns:
            return alias
    # Case-insensitive fallback
    for col in raw.columns:
        if col.lower().strip() == canonical.replace("_", ""):
            return col
    return None


def _safe_num(df: pd.DataFrame, col: str | None, default: float) -> pd.Series:
    if col and col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def _find_csv(path: Path, target: str) -> Path | None:
    """Search recursively for a CSV file matching target name."""
    for f in path.rglob("*.csv"):
        if f.name == target:
            return f
    return None


def _kagglehub_available() -> bool:
    try:
        import kagglehub  # noqa: PLC0415
        return True
    except ImportError:
        return False
