"""Dataset validation — schema detection, column mapping, and quality reporting.

Usage:
    validator = DatasetValidator()
    report = validator.validate(traffic_csv="data/raw/traffic.csv")
    print(report.markdown())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Known column name aliases for each canonical feature.
COLUMN_ALIASES: dict[str, list[str]] = {
    "hour": ["hour", "hour_of_day", "hr", "time_hour"],
    "day_of_week": ["day_of_week", "weekday", "day", "dow"],
    "is_weekend": ["is_weekend", "weekend"],
    "temperature_c": ["temperature", "temp", "temperature_c", "temp_c", "air_temp"],
    "precipitation_mm": ["precipitation", "rain", "rainfall", "precip", "precipitation_mm"],
    "wind_speed_kmh": ["wind", "wind_speed", "wind_speed_kmh", "windspeed"],
    "free_flow_speed_kmh": ["free_flow_speed", "average_speed", "speed", "free_flow_speed_kmh"],
    "length_km": ["length", "road_length", "length_km", "distance_km"],
    "capacity_vph": ["capacity", "capacity_vph", "road_capacity"],
    "volume_vph": ["volume", "traffic_volume", "vehicle_count", "count", "volume_vph"],
    "congestion_ratio": ["congestion_ratio", "congestion", "ratio", "tci"],
    "accident_severity": ["severity", "accident_severity", "is_high_risk", "fatal", "casualties"],
}

REQUIRED_TRAFFIC_FEATURES = [
    "hour", "day_of_week", "temperature_c", "precipitation_mm",
    "wind_speed_kmh", "free_flow_speed_kmh", "length_km", "capacity_vph",
]

REQUIRED_RISK_FEATURES = [
    "hour", "day_of_week", "temperature_c", "precipitation_mm",
    "wind_speed_kmh", "volume_vph", "congestion_ratio", "length_km",
]


@dataclass
class ColumnMatch:
    canonical: str
    found_column: str | None
    confidence: float  # 0.0-1.0
    message: str = ""


@dataclass
class DatasetReport:
    path: str
    rows: int
    columns: list[str]
    matches: list[ColumnMatch]
    missing_required: list[str]
    has_target: bool
    n_numeric_cols: int
    n_categorical_cols: int
    missing_rate: dict[str, float]
    row_count_valid: bool
    passed: bool
    warnings: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        lines = [
            f"## Dataset Validation Report: `{self.path}`",
            "",
            f"- **Rows:** {self.rows}",
            f"- **Columns detected:** {len(self.columns)}",
            f"- **Required features found:** {len(self.matches) - len(self.missing_required)}/{len(self.matches)}",
            f"- **Target column present:** {self.has_target}",
            f"- **Passed validation:** {'✅' if self.passed else '❌'}",
            "",
            "### Column Mapping",
            "",
        ]
        for m in self.matches:
            icon = "✅" if m.found_column else "⚠️"
            lines.append(f"| {m.canonical} | {m.found_column or '—'} | {m.confidence:.0%} | {m.message} |")
        if self.missing_required:
            lines.extend(["", "### Missing Required Columns", ""])
            for col in self.missing_required:
                lines.append(f"- ❌ `{col}` — no matching column found")
        if self.warnings:
            lines.extend(["", "### Warnings", ""])
            for w in self.warnings:
                lines.append(f"- ⚠️ {w}")
        return "\n".join(lines)


class DatasetValidator:
    """Validates CSV datasets and maps columns to the canonical feature schema."""

    def __init__(self, known_aliases: dict[str, list[str]] | None = None) -> None:
        self._aliases = known_aliases or COLUMN_ALIASES

    def detect_schema(self, df: pd.DataFrame) -> dict[str, str]:
        """Detect which canonical features exist in a DataFrame.

        Returns:
            ``{canonical_name: actual_column_name}`` for every match found.
        """
        detected: dict[str, str] = {}
        raw_cols_lower = {c.lower().strip(): c for c in df.columns}

        for canonical, aliases in self._aliases.items():
            for alias in aliases:
                if alias in raw_cols_lower:
                    detected[canonical] = raw_cols_lower[alias]
                    break
        return detected

    def validate_traffic(self, path: str | Path) -> DatasetReport:
        """Validate a traffic CSV against the required feature schema."""
        df = pd.read_csv(path)
        return self._build_report(path, df, REQUIRED_TRAFFIC_FEATURES, "volume_vph")

    def validate_risk(self, path: str | Path) -> DatasetReport:
        """Validate a risk/accident CSV against the required feature schema."""
        df = pd.read_csv(path)
        return self._build_report(path, df, REQUIRED_RISK_FEATURES, "accident_severity")

    def validate_custom(
        self, path: str | Path, required: list[str], target: str | None = None
    ) -> DatasetReport:
        """Validate any CSV against custom requirements."""
        df = pd.read_csv(path)
        return self._build_report(path, df, required, target)

    def _build_report(
        self, path: str | Path, df: pd.DataFrame, required: list[str], target_key: str | None
    ) -> DatasetReport:
        path_str = str(path)
        detected = self.detect_schema(df)
        matches: list[ColumnMatch] = []
        missing: list[str] = []
        warnings: list[str] = []

        all_canonicals = list(self._aliases)
        for canonical in all_canonicals:
            found = detected.get(canonical)
            if found:
                col = df[found]
                n_null = col.isna().sum()
                null_pct = n_null / len(df)
                if col.dtype in ("object", "string"):
                    confidence = 0.6
                elif col.dtype in ("int64", "float64"):
                    confidence = 0.9
                else:
                    confidence = 0.7
                msg = f"matched as `{found}` ({col.dtype}, {null_pct:.0%} null)"
            else:
                confidence = 0.0
                msg = "not found"
                if canonical in required:
                    missing.append(canonical)
            matches.append(ColumnMatch(canonical, found, confidence, msg))

        has_target = target_key is not None and target_key in detected

        if len(df) < 100:
            warnings.append(f"Only {len(df)} rows — consider collecting more data (recommended >= 1000)")

        missing_rate = {
            col: float(df[col].isna().mean())
            for col in df.columns
            if col in detected.values()
        }
        high_missing = [c for c, r in missing_rate.items() if r > 0.3]
        if high_missing:
            warnings.append(f"High missing rate (>30%) in columns: {high_missing}")

        return DatasetReport(
            path=path_str,
            rows=len(df),
            columns=list(df.columns),
            matches=matches,
            missing_required=missing,
            has_target=has_target,
            n_numeric_cols=len(df.select_dtypes(include="number").columns),
            n_categorical_cols=len(df.select_dtypes(include="object").columns),
            missing_rate=missing_rate,
            row_count_valid=len(df) >= 100,
            passed=len(missing) == 0 and len(df) >= 100,
            warnings=warnings,
        )
