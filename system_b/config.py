"""Typed configuration for System B (Pydantic v2 + YAML).

``load_config`` parses ``system_b/configs/config.yaml`` into validated models. Secrets
(the Airtable Personal Access Token) are never stored here — they are resolved at
runtime via :func:`src.config.get_secret`, which reads ``os.environ`` first (a local
``.env`` is auto-loaded) and falls back to Streamlit secrets.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

# Reuse System A's secret resolver (loads .env once, then env). Keeping a
# single resolver avoids duplicating the .env-loading logic across the two systems.
from src.config import get_secret  # noqa: F401  (re-exported for callers)

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "config.yaml"

# Env var / secret names holding the Airtable Personal Access Token, in priority order.
# Multiple aliases are accepted so either AIRTABLE_API_KEY or AIRTABLE_PAT works.
AIRTABLE_TOKEN_ENVS = ("AIRTABLE_API_KEY", "AIRTABLE_PAT", "AIRTABLE_TOKEN")


class AirtableConfig(BaseModel):
    """Connection details for the Airtable base (token resolved separately)."""

    base_id: str
    api_url: str = "https://api.airtable.com/v0"
    timeout_s: int = 15
    page_size: int = 100
    tables: dict[str, str] = Field(default_factory=dict)

    def table(self, key: str) -> str:
        """Return the Airtable table name for a logical key (e.g. ``"vehicles"``)."""
        try:
            return self.tables[key]
        except KeyError as exc:  # pragma: no cover - config error surfaced clearly
            raise KeyError(
                f"No Airtable table configured for {key!r}; "
                f"known: {sorted(self.tables)}"
            ) from exc


class FormsConfig(BaseModel):
    """Public Airtable form embed URLs (rendered in the dashboard)."""

    vehicle_registration: str
    vehicle_usage_log: str


class ModelPaths(BaseModel):
    """Filesystem locations of the trained ML artifacts."""

    maintenance_cost_path: str = "models/maintenance_cost_model.joblib"
    vehicle_health_path: str = "models/vehicle_health_model.joblib"
    metadata_path: str = "models/system_b_model_metadata.json"

    def resolved(self) -> "ModelPaths":
        """Return a copy with paths made absolute against the project root."""

        def _abs(p: str) -> str:
            path = Path(p)
            return str(path if path.is_absolute() else PROJECT_ROOT / path)

        return ModelPaths(
            maintenance_cost_path=_abs(self.maintenance_cost_path),
            vehicle_health_path=_abs(self.vehicle_health_path),
            metadata_path=_abs(self.metadata_path),
        )


class Thresholds(BaseModel):
    """Business rules for derived metrics, health scoring and compliance alerts."""

    service_overdue_ratio: float = 1.0  # days_since_service / service_frequency_days
    critical_overdue_ratio: float = 1.5
    compliance_warn_days: int = 30  # warn when remaining compliance days < this
    high_odometer_km: float = 150_000.0
    old_vehicle_years: float = 15.0


class AppConfig(BaseModel):
    """Fully-parsed System B configuration."""

    app_name: str = "CityVehicle — System B"
    city_default: str = "Bengaluru"
    airtable: AirtableConfig
    forms: FormsConfig
    models: ModelPaths = Field(default_factory=ModelPaths)
    thresholds: Thresholds = Field(default_factory=Thresholds)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate the System B YAML config.

    Args:
        path: Path to the YAML config file.

    Returns:
        A parsed, validated :class:`AppConfig`.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"System B config not found: {config_path}")

    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    return AppConfig(
        app_name=raw.get("app_name", "CityVehicle — System B"),
        city_default=raw.get("city_default", "Bengaluru"),
        airtable=AirtableConfig(**raw["airtable"]),
        forms=FormsConfig(**raw["forms"]),
        models=ModelPaths(**raw.get("models", {})).resolved(),
        thresholds=Thresholds(**raw.get("thresholds", {})),
    )


@lru_cache(maxsize=1)
def get_airtable_token() -> str | None:
    """Resolve the Airtable Personal Access Token from env/secrets (or ``None``).

    Checks each name in :data:`AIRTABLE_TOKEN_ENVS` in order and returns the first set.
    """
    for name in AIRTABLE_TOKEN_ENVS:
        token = get_secret(name)
        if token:
            return token
    return None
