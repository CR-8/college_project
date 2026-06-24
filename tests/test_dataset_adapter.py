"""Tests for the dataset adapter and validator."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.dataset_adapter import DatasetAdapter
from src.data.dataset_validator import DatasetValidator, REQUIRED_TRAFFIC_FEATURES


class TestDatasetValidator:
    def test_detect_schema_traffic(self) -> None:
        df = pd.DataFrame({
            "hour": [8, 9, 10],
            "temperature": [27.0, 28.0, 29.0],
            "rain": [0.0, 0.5, 1.0],
            "volume": [1000, 2000, 3000],
        })
        validator = DatasetValidator()
        detected = validator.detect_schema(df)
        assert "hour" in detected
        assert "temperature_c" in detected
        assert "precipitation_mm" in detected
        assert "volume_vph" in detected

    def test_validate_traffic_passes(self, tmp_path: pytest.TempPathFactory) -> None:
        df = pd.DataFrame({
            "hour": range(200), "day_of_week": [0]*200, "temperature": [27]*200,
            "rain": [0]*200, "wind": [8]*200, "speed": [40]*200,
            "length": [8]*200, "capacity": [7000]*200, "volume": [5000]*200,
        })
        path = tmp_path / "traffic.csv"
        df.to_csv(path, index=False)
        validator = DatasetValidator()
        report = validator.validate_traffic(str(path))
        assert report.passed
        assert report.has_target

    def test_validate_traffic_fails_on_missing(self, tmp_path: pytest.TempPathFactory) -> None:
        df = pd.DataFrame({"hour": [1, 2]})
        path = tmp_path / "bad.csv"
        df.to_csv(path, index=False)
        validator = DatasetValidator()
        report = validator.validate_traffic(str(path))
        assert not report.passed
        assert len(report.missing_required) > 0

    def test_report_markdown_generation(self, tmp_path: pytest.TempPathFactory) -> None:
        df = pd.DataFrame({"hour": [1], "temperature": [27], "rain": [0]})
        path = tmp_path / "test.csv"
        df.to_csv(path, index=False)
        validator = DatasetValidator()
        report = validator.validate_custom(str(path), ["hour", "temperature_c"])
        md = report.markdown()
        assert "Dataset Validation Report" in md
        assert "hour" in md


class TestDatasetAdapter:
    def test_load_traffic_synthetic_when_no_path(self) -> None:
        adapter = DatasetAdapter()
        df = adapter.load_traffic(None, synthetic_fallback=True, synthetic_rows=100)
        assert adapter.used_fallback
        assert len(df) >= 100

    def test_load_traffic_from_valid_csv(self, tmp_path: pytest.TempPathFactory) -> None:
        df = pd.DataFrame({
            "hour": range(24), "day_of_week": [0]*24, "temperature": [27]*24,
            "rain": [0]*24, "wind": [8]*24, "speed": [40]*24,
            "length": [8]*24, "capacity": [7000]*24, "volume_vph": [5000]*24,
        })
        path = tmp_path / "traffic.csv"
        df.to_csv(path, index=False)
        adapter = DatasetAdapter()
        result = adapter.load_traffic(str(path), synthetic_fallback=False)
        assert not adapter.used_fallback
        assert len(result) == 24
        # Check all expected columns
        from src.twin.features import TRAFFIC_FEATURES, TRAFFIC_TARGET
        for col in TRAFFIC_FEATURES + [TRAFFIC_TARGET]:
            assert col in result.columns

    def test_load_traffic_fallback_on_bad_csv(self, tmp_path: pytest.TempPathFactory) -> None:
        df = pd.DataFrame({"irrelevant": [1, 2, 3]})
        path = tmp_path / "bad.csv"
        df.to_csv(path, index=False)
        adapter = DatasetAdapter()
        result = adapter.load_traffic(str(path), synthetic_fallback=True, synthetic_rows=50)
        assert adapter.used_fallback
        assert len(result) >= 50

    def test_load_risk_synthetic_when_no_path(self) -> None:
        adapter = DatasetAdapter()
        df = adapter.load_risk(None, synthetic_fallback=True, synthetic_rows=100)
        assert adapter.used_fallback
        assert len(df) >= 100

    def test_load_risk_from_valid_csv(self, tmp_path: pytest.TempPathFactory) -> None:
        df = pd.DataFrame({
            "hour": [8, 9, 10], "day_of_week": [0, 0, 0],
            "temperature": [27, 28, 29], "rain": [0.0, 0.5, 0.0],
            "wind": [8, 10, 7], "severity": [0, 1, 2],
            "volume": [5000, 6000, 7000],
        })
        path = tmp_path / "accidents.csv"
        df.to_csv(path, index=False)
        adapter = DatasetAdapter()
        result = adapter.load_risk(str(path), synthetic_fallback=False)
        assert not adapter.used_fallback
        from src.twin.features import RISK_FEATURES, RISK_TARGET
        for col in RISK_FEATURES + [RISK_TARGET]:
            assert col in result.columns
