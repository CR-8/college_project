"""Dataset adapter — auto-detect schema, map columns, and produce clean DataFrames.

Serves as the primary entry point for loading user-supplied CSVs, replacing
the fragile per-dataset adapters in ``scripts/train_models.py``.

Usage:
    adapter = DatasetAdapter()
    traffic_df = adapter.load_traffic("data/raw/traffic.csv")
    report = adapter.last_report
    print(report.markdown())
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset_validator import (
    COLUMN_ALIASES,
    DatasetReport,
    DatasetValidator,
)
from src.twin.features import (
    RISK_FEATURES,
    RISK_TARGET,
    TRAFFIC_FEATURES,
    TRAFFIC_TARGET,
)
from src.twin.scoring import bpr_congestion_ratio

logger = logging.getLogger(__name__)


class DatasetAdapter:
    """Auto-detect and adapt CSV datasets to the training feature schema."""

    def __init__(self) -> None:
        self._validator = DatasetValidator()
        self.last_report: DatasetReport | None = None
        self._used_fallback = False

    @property
    def used_fallback(self) -> bool:
        return self._used_fallback

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def load_traffic(
        self,
        path: str | Path | None = None,
        *,
        synthetic_fallback: bool = True,
        synthetic_rows: int = 20000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Load a traffic CSV, auto-detect columns, and produce a clean frame.

        Args:
            path: Path to traffic CSV. ``None`` uses synthetic data.
            synthetic_fallback: If True and the CSV is invalid, use synthetic data.
            synthetic_rows: Row count for synthetic fallback.
            seed: RNG seed for synthetic data.

        Returns:
            A DataFrame with ``TRAFFIC_FEATURES + [TRAFFIC_TARGET]`` columns.
        """
        self._used_fallback = False

        if path is None:
            logger.warning("No traffic CSV path given; using synthetic data")
            self._used_fallback = True
            return self._synthesize_traffic(synthetic_rows, seed)

        path = Path(path)
        if not path.exists():
            logger.warning("Traffic CSV not found: %s; using synthetic", path)
            self._used_fallback = True
            return self._synthesize_traffic(synthetic_rows, seed)

        report = self._validator.validate_traffic(path)
        self.last_report = report

        if not report.passed and synthetic_fallback:
            logger.warning(
                "Traffic CSV %s failed validation (%d missing features); using synthetic",
                path, len(report.missing_required),
            )
            self._used_fallback = True
            return self._synthesize_traffic(synthetic_rows, seed)

        raw = pd.read_csv(path)
        return self._adapt_traffic_frame(raw, report)

    def load_risk(
        self,
        path: str | Path | None = None,
        traffic_df: pd.DataFrame | None = None,
        *,
        synthetic_fallback: bool = True,
        synthetic_rows: int = 20000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Load a risk/accident CSV, auto-detect columns, and produce a clean frame.

        Args:
            path: Path to risk CSV. ``None`` uses synthetic data.
            traffic_df: Optional traffic frame for volume/congestion merging.
            synthetic_fallback: If True and the CSV is invalid, use synthetic data.
            synthetic_rows: Row count for synthetic fallback.
            seed: RNG seed for synthetic data.

        Returns:
            A DataFrame with ``RISK_FEATURES + [RISK_TARGET]`` columns.
        """
        self._used_fallback = False

        if path is None:
            logger.warning("No risk CSV path given; using synthetic data")
            self._used_fallback = True
            return self._synthesize_risk(synthetic_rows, seed)

        path = Path(path)
        if not path.exists():
            logger.warning("Risk CSV not found: %s; using synthetic", path)
            self._used_fallback = True
            return self._synthesize_risk(synthetic_rows, seed)

        report = self._validator.validate_risk(path)
        self.last_report = report

        if not report.passed and synthetic_fallback:
            logger.warning(
                "Risk CSV %s failed validation (%d missing features); using synthetic",
                path, len(report.missing_required),
            )
            self._used_fallback = True
            return self._synthesize_risk(synthetic_rows, seed)

        raw = pd.read_csv(path)
        return self._adapt_risk_frame(raw, report, traffic_df)

    # ------------------------------------------------------------------ #
    # Internal: adapt detected frames
    # ------------------------------------------------------------------ #
    def _adapt_traffic_frame(self, raw: pd.DataFrame, report: DatasetReport) -> pd.DataFrame:
        """Map detected columns onto TRAFFIC_FEATURES + target."""
        detected = {
            m.canonical: m.found_column
            for m in report.matches
            if m.found_column is not None
        }
        df = pd.DataFrame(index=raw.index)

        # Time features
        dt_col = detected.get("hour") or detected.get("day_of_week")
        if dt_col is None:
            dt_col_detected = self._detect_datetime(raw)
            if dt_col_detected:
                ts = pd.to_datetime(raw[dt_col_detected], errors="coerce")
                df["hour"] = ts.dt.hour.fillna(12).astype(float)
                df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(float)
            else:
                df["hour"] = 12.0
                df["day_of_week"] = 0.0
        else:
            df["hour"] = self._safe_numeric(raw, detected.get("hour"), 12.0)
            df["day_of_week"] = self._safe_numeric(raw, detected.get("day_of_week"), 0.0)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)

        df["temperature_c"] = self._safe_numeric(raw, detected.get("temperature_c"), 27.0)
        df["precipitation_mm"] = self._safe_numeric(raw, detected.get("precipitation_mm"), 0.0)
        df["wind_speed_kmh"] = self._safe_numeric(raw, detected.get("wind_speed_kmh"), 8.0)
        df["free_flow_speed_kmh"] = self._safe_numeric(raw, detected.get("free_flow_speed_kmh"), 40.0)
        df["length_km"] = self._safe_numeric(raw, detected.get("length_km"), 8.0)
        df["capacity_vph"] = self._safe_numeric(raw, detected.get("capacity_vph"), 7000.0)

        vol_col = detected.get(TRAFFIC_TARGET)
        if vol_col:
            df[TRAFFIC_TARGET] = pd.to_numeric(raw[vol_col], errors="coerce")
        else:
            df[TRAFFIC_TARGET] = df["capacity_vph"] * 0.6

        df = df.dropna(subset=[TRAFFIC_TARGET])
        for col in TRAFFIC_FEATURES:
            if col not in df.columns:
                df[col] = 0.0
        logger.info("Adapted traffic frame: %d rows, %d features", len(df), len(TRAFFIC_FEATURES))
        return df[TRAFFIC_FEATURES + [TRAFFIC_TARGET]]

    def _adapt_risk_frame(
        self, raw: pd.DataFrame, report: DatasetReport, traffic_df: pd.DataFrame | None
    ) -> pd.DataFrame:
        """Map detected columns onto RISK_FEATURES + target."""
        detected = {
            m.canonical: m.found_column
            for m in report.matches
            if m.found_column is not None
        }
        df = pd.DataFrame(index=raw.index)

        dt_col = detected.get("hour") or detected.get("day_of_week")
        if dt_col is None:
            dt_col_detected = self._detect_datetime(raw)
            if dt_col_detected:
                ts = pd.to_datetime(raw[dt_col_detected], errors="coerce")
                df["hour"] = ts.dt.hour.fillna(12).astype(float)
                df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(float)
            else:
                df["hour"] = 12.0
                df["day_of_week"] = 0.0
        else:
            df["hour"] = self._safe_numeric(raw, detected.get("hour"), 12.0)
            df["day_of_week"] = self._safe_numeric(raw, detected.get("day_of_week"), 0.0)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)

        df["temperature_c"] = self._safe_numeric(raw, detected.get("temperature_c"), 27.0)
        df["precipitation_mm"] = self._safe_numeric(raw, detected.get("precipitation_mm"), 0.0)
        df["wind_speed_kmh"] = self._safe_numeric(raw, detected.get("wind_speed_kmh"), 8.0)
        df["length_km"] = self._safe_numeric(raw, detected.get("length_km"), 8.0)

        # Volume & congestion: merge from traffic if available
        if traffic_df is not None and not traffic_df.empty and "hour" in traffic_df.columns:
            traffic_hourly = traffic_df.groupby("hour")[[TRAFFIC_TARGET, "capacity_vph"]].mean().reset_index()
            merged = df.merge(traffic_hourly, on="hour", how="left")
            df["volume_vph"] = merged[TRAFFIC_TARGET].fillna(traffic_df[TRAFFIC_TARGET].median())
            cap = merged["capacity_vph"].fillna(6500.0)
            df["congestion_ratio"] = [bpr_congestion_ratio(v, c) for v, c in zip(df["volume_vph"], cap)]
        elif detected.get("volume_vph") or detected.get("congestion_ratio"):
            df["volume_vph"] = self._safe_numeric(raw, detected.get("volume_vph"), 5000.0)
            cr = self._safe_numeric(raw, detected.get("congestion_ratio"), 1.5)
            df["congestion_ratio"] = cr.clip(1.0)
        else:
            df["volume_vph"] = 5000.0
            df["congestion_ratio"] = 1.5

        # Risk target from severity column
        sev_col = detected.get("accident_severity")
        if sev_col:
            sev = pd.to_numeric(raw[sev_col], errors="coerce").fillna(0)
            threshold = float(sev.median()) if sev.nunique() > 2 else 0.5
            df[RISK_TARGET] = (sev >= threshold).astype(int)
        else:
            df[RISK_TARGET] = 0

        df = df.dropna(subset=[RISK_TARGET])
        for col in RISK_FEATURES:
            if col not in df.columns:
                df[col] = 0.0
        logger.info("Adapted risk frame: %d rows, %d features", len(df), len(RISK_FEATURES))
        return df[RISK_FEATURES + [RISK_TARGET]]

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _safe_numeric(df: pd.DataFrame, col: str | None, default: float) -> pd.Series:
        if col and col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(default)
        return pd.Series(default, index=df.index, dtype=float)

    @staticmethod
    def _detect_datetime(df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if col.lower() in ("date", "datetime", "timestamp", "time"):
                return col
        return None

    # ------------------------------------------------------------------ #
    # Synthetic fallback generators (mirror existing logic for consistency)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _synthesize_traffic(n: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        hour = rng.integers(0, 24, n).astype(float)
        dow = rng.integers(0, 7, n).astype(float)
        is_weekend = (dow >= 5).astype(float)
        temp = rng.normal(27, 4, n).clip(15, 42)
        precip = (rng.random(n) < 0.2) * rng.exponential(4, n)
        wind = rng.normal(10, 5, n).clip(0, 50)
        free_flow_speed = rng.choice([35, 38, 42, 45], n).astype(float)
        length = rng.uniform(4, 12, n)
        capacity = rng.choice([6000, 7200, 8000], n).astype(float)

        morning = np.exp(-((hour - 9) ** 2) / (2 * 1.6**2))
        evening = np.exp(-((hour - 18) ** 2) / (2 * 1.8**2))
        load = 0.18 + 0.64 * np.maximum(morning, evening)
        load = load * np.where(is_weekend > 0, 0.7, 1.0)
        load = load * np.where(precip > 0.5, 1.08, 1.0)
        volume = (capacity * load * rng.normal(1.0, 0.07, n)).clip(0, capacity * 1.2)

        return pd.DataFrame({
            "hour": hour, "day_of_week": dow, "is_weekend": is_weekend,
            "temperature_c": temp, "precipitation_mm": precip, "wind_speed_kmh": wind,
            "free_flow_speed_kmh": free_flow_speed, "length_km": length, "capacity_vph": capacity,
            TRAFFIC_TARGET: volume,
        })

    @staticmethod
    def _synthesize_risk(n: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        traffic = DatasetAdapter._synthesize_traffic(n, seed)
        df = traffic.copy()
        df["congestion_ratio"] = [
            bpr_congestion_ratio(v, c) for v, c in zip(df[TRAFFIC_TARGET], df["capacity_vph"])
        ]
        df[TRAFFIC_TARGET] = df[TRAFFIC_TARGET]
        rain_term = (df["precipitation_mm"] / 8.0).clip(0, 1)
        night_term = ((df["hour"] >= 21) | (df["hour"] <= 5)).astype(float)
        congestion_term = ((df["congestion_ratio"] - 1.0) / 1.5).clip(0, 1)
        logit = -1.6 + 2.4 * rain_term + 1.0 * night_term + 1.4 * congestion_term
        prob = 1.0 / (1.0 + np.exp(-logit))
        df[RISK_TARGET] = (rng.random(n) < prob).astype(int)
        return df[RISK_FEATURES + [RISK_TARGET]]
