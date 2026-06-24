"""Accident/risk dataset registry — discover, download, and adapt Kaggle accident datasets.

Supports automatic detection of Kaggle credentials, dataset download via
kagglehub, schema mapping to canonical risk features, severity binarization,
and graceful fallback to synthetic data.

Usage:
    registry = AccidentDatasetRegistry()
    df, source_name = registry.load(traffic_df=...)
    # df has RISK_FEATURES + [RISK_TARGET] columns
    # source_name is "REAL_DATA:US Accidents" or "SYNTHETIC_FALLBACK"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.twin.features import RISK_FEATURES, RISK_TARGET, TRAFFIC_TARGET
from src.twin.scoring import bpr_congestion_ratio

logger = logging.getLogger(__name__)

SOURCE_TAG_REAL = "REAL_DATA"
SOURCE_TAG_FALLBACK = "SYNTHETIC_FALLBACK"


@dataclass
class AccidentSource:
    """Definition of one Kaggle accident dataset that can be adapted."""

    name: str
    kaggle_owner: str
    kaggle_dataset: str
    filename: str
    column_map: dict[str, str]  # canonical -> actual column name in CSV
    severity_column: str
    severity_threshold: float  # binarize: >= threshold = high risk (1)
    delimiter: str = ","
    encoding: str = "utf-8"
    description: str = ""
    date_column: str | None = "Start_Time"
    date_format: str | None = None
    extra_parsers: list[Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame]] = field(default_factory=list)
    sample_limit: int | None = 50000  # cap for memory


# ------------------------------------------------------------------ #
# Source-specific adapters (must be defined before ACCIDENT_SOURCES)
# ------------------------------------------------------------------ #


def _adapt_us_accidents(df: pd.DataFrame, traffic_df: pd.DataFrame | None) -> pd.DataFrame:
    if "length_km" not in df.columns:
        df["length_km"] = 1.0
    return df


def _adapt_india_accidents(df: pd.DataFrame, traffic_df: pd.DataFrame | None) -> pd.DataFrame:
    if "wind_speed_kmh" not in df.columns:
        df["wind_speed_kmh"] = 8.0
    return df


def _adapt_uk_accidents(df: pd.DataFrame, traffic_df: pd.DataFrame | None) -> pd.DataFrame:
    if "wind_speed_kmh" not in df.columns:
        df["wind_speed_kmh"] = 12.0
    if "precipitation_mm" not in df.columns:
        df["precipitation_mm"] = 0.0
    if "temperature_c" not in df.columns:
        df["temperature_c"] = 12.0
    if "length_km" not in df.columns:
        df["length_km"] = 0.5
    return df


# Known accident datasets on Kaggle, ordered by preference.
ACCIDENT_SOURCES: list[AccidentSource] = [
    AccidentSource(
        name="US Accidents (2016-2025)",
        kaggle_owner="sobhanmoosavi",
        kaggle_dataset="us-accidents",
        filename="US_Accidents_March23.csv",
        column_map={
            "temperature_c": "Temperature(F)",
            "precipitation_mm": "Precipitation(in)",
            "wind_speed_kmh": "Wind_Speed(mph)",
            "hour": "Hour",
            "day_of_week": "Weekday",
        },
        severity_column="Severity",
        severity_threshold=3,  # 1-4 scale; >=3 is high risk
        date_column="Start_Time",
        description="4.2M US accidents (2016-2023) with weather, location, severity",
        extra_parsers=[_adapt_us_accidents],
        sample_limit=50000,
    ),
    AccidentSource(
        name="India Road Accidents",
        kaggle_owner="khushikyad001",
        kaggle_dataset="india-road-accident-dataset-predictive-analysis",
        filename="accident_prediction_india.csv",
        column_map={
            "temperature_c": "Temperature",
            "precipitation_mm": "Rainfall",
            "hour": "Hour",
            "day_of_week": "Day_of_Week",
        },
        severity_column="Accident_Severity",
        severity_threshold=2,  # 1-3 scale; >=2 is high risk
        date_column="Accident_Date",
        description="Indian road accidents with weather and road conditions",
        extra_parsers=[_adapt_india_accidents],
        sample_limit=50000,
    ),
    AccidentSource(
        name="Road Traffic Accidents UK",
        kaggle_owner="daveianhickey",
        kaggle_dataset="road-traffic-accidents-uk-2019",
        filename="roadAccidents2019.csv",
        column_map={
            "temperature_c": "Temperature",
            "hour": "Hour",
            "day_of_week": "Day_of_Week",
        },
        severity_column="Accident_Severity",
        severity_threshold=2,
        date_column="Date",
        description="UK road traffic accidents 2019 with weather conditions",
        extra_parsers=[_adapt_uk_accidents],
        sample_limit=50000,
    ),
]


class AccidentDatasetRegistry:
    """Discover, download, and adapt real accident datasets via KaggleHub.

    Tries each source in priority order. Falls back to synthetic if all fail.
    Requires a traffic DataFrame for volume/congestion feature merging.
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
        traffic_df: pd.DataFrame | None = None,
        *,
        synthetic_fallback: bool = True,
        synthetic_rows: int = 20000,
        seed: int = 42,
    ) -> tuple[pd.DataFrame, str]:
        """Load the best available accident dataset.

        Args:
            traffic_df: Optional traffic DataFrame for merging volume/congestion features.

        Returns:
            (DataFrame with RISK_FEATURES + [RISK_TARGET], source_label)
        """
        if not self.has_real_data_capability:
            logger.warning("KaggleHub not available; using synthetic accident data")
            return self._fallback(synthetic_rows, seed)

        for source in ACCIDENT_SOURCES:
            try:
                result = self._try_source(source, traffic_df)
                if result is not None:
                    df, label = result
                    if len(df) >= 50:
                        logger.info("Loaded %d rows from %s (%s)", len(df), source.name, label)
                        return df, label
                    logger.warning("Too few rows (%d) from %s", len(df), source.name)
            except Exception as exc:
                logger.warning("Source %s failed: %s", source.name, exc)
                continue

        if synthetic_fallback:
            return self._fallback(synthetic_rows, seed)
        raise RuntimeError("No accident data sources available and synthetic fallback disabled")

    def _try_source(
        self, source: AccidentSource, traffic_df: pd.DataFrame | None
    ) -> tuple[pd.DataFrame, str] | None:
        """Download an accident Kaggle dataset, adapt to canonical schema."""
        assert self._kagglehub is not None
        logger.info("Attempting Kaggle dataset: %s/%s", source.kaggle_owner, source.kaggle_dataset)

        path = self._kagglehub.dataset_download(f"{source.kaggle_owner}/{source.kaggle_dataset}")
        csv_path = _find_csv(Path(path), source.filename)
        if csv_path is None:
            logger.warning("File %s not found in %s", source.filename, path)
            return None

        nrows = source.sample_limit
        raw = pd.read_csv(csv_path, delimiter=source.delimiter, encoding=source.encoding, low_memory=False, nrows=nrows)

        logger.info("Raw %s: %d rows, cols: %s", source.name, len(raw), list(raw.columns)[:8])
        return self._adapt(source, raw, traffic_df)

    def _adapt(
        self, source: AccidentSource, raw: pd.DataFrame, traffic_df: pd.DataFrame | None
    ) -> tuple[pd.DataFrame, str] | None:
        """Map source columns to canonical risk features."""
        df = pd.DataFrame(index=raw.index)

        # --- Temporal features ---
        if source.date_column and source.date_column in raw.columns:
            ts = pd.to_datetime(raw[source.date_column], errors="coerce", format=source.date_format)
            df["hour"] = ts.dt.hour.fillna(12).astype(float)
            df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(float)
        else:
            hour_col = _resolve_acc(source, raw, "hour")
            dow_col = _resolve_acc(source, raw, "day_of_week")
            df["hour"] = _safe_num(raw, hour_col, 12.0)
            df["day_of_week"] = _safe_num(raw, dow_col, 0.0)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)

        # --- Weather features ---
        temp_col = _resolve_acc(source, raw, "temperature_c")
        precip_col = _resolve_acc(source, raw, "precipitation_mm")
        wind_col = _resolve_acc(source, raw, "wind_speed_kmh")

        if temp_col:
            # Handle unit conversions (US dataset uses Fahrenheit)
            temp = pd.to_numeric(raw[temp_col], errors="coerce")
            if source.name == "US Accidents (2016-2025)":
                temp = (temp - 32) * 5.0 / 9.0  # F -> C
            df["temperature_c"] = temp.fillna(27.0).clip(-10, 55)
        else:
            df["temperature_c"] = 27.0

        if precip_col:
            precip = pd.to_numeric(raw[precip_col], errors="coerce")
            if source.name == "US Accidents (2016-2025)":
                precip = precip * 25.4  # inches -> mm
            df["precipitation_mm"] = precip.fillna(0.0).clip(0)
        else:
            df["precipitation_mm"] = 0.0

        df["wind_speed_kmh"] = _safe_num(raw, wind_col, 8.0).clip(0)
        if source.name == "US Accidents (2016-2025)":
            df["wind_speed_kmh"] = df["wind_speed_kmh"] * 1.609  # mph -> km/h

        # --- Volume & congestion from traffic_df ---
        if traffic_df is not None and not traffic_df.empty and "hour" in traffic_df.columns:
            avg_traffic = traffic_df.groupby("hour")[[TRAFFIC_TARGET, "capacity_vph"]].mean().reset_index()
            merged = df.merge(avg_traffic, on="hour", how="left")
            df["volume_vph"] = merged[TRAFFIC_TARGET].fillna(traffic_df[TRAFFIC_TARGET].median())
            cap = merged["capacity_vph"].fillna(6500.0)
            df["congestion_ratio"] = [
                bpr_congestion_ratio(float(v), float(c)) for v, c in zip(df["volume_vph"], cap)
            ]
        else:
            df["volume_vph"] = 5000.0
            df["congestion_ratio"] = 1.5

        # --- Road geometry ---
        df["length_km"] = 8.0  # default

        # --- Target: binarize severity ---
        if source.severity_column in raw.columns:
            sev = pd.to_numeric(raw[source.severity_column], errors="coerce").fillna(0)
            df[RISK_TARGET] = (sev >= source.severity_threshold).astype(int)
        else:
            logger.warning("Severity column %s not found in %s", source.severity_column, source.name)
            return None

        # --- Extra parsers ---
        for parser in source.extra_parsers:
            df = parser(df, traffic_df)

        # --- Validate ---
        df = df.dropna(subset=[RISK_TARGET])
        if len(df) < 50:
            return None

        for col in RISK_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

        label = f"{SOURCE_TAG_REAL}:{source.name}"
        return df[RISK_FEATURES + [RISK_TARGET]], label

    @staticmethod
    def _fallback(n: int, seed: int) -> tuple[pd.DataFrame, str]:
        from src.data.dataset_adapter import DatasetAdapter
        logger.warning("Using SYNTHETIC accident data (no real dataset available)")
        df = DatasetAdapter._synthesize_risk(n, seed)
        return df, SOURCE_TAG_FALLBACK


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #


def _resolve_acc(source: AccidentSource, raw: pd.DataFrame, canonical: str) -> str | None:
    if canonical in source.column_map:
        alias = source.column_map[canonical]
        if alias in raw.columns:
            return alias
    for col in raw.columns:
        if col.lower().strip() == canonical.replace("_", ""):
            return col
    return None


def _safe_num(df: pd.DataFrame, col: str | None, default: float) -> pd.Series:
    if col and col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def _find_csv(path: Path, target: str) -> Path | None:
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
