"""Typed configuration loading and secret resolution.

``load_config`` parses ``configs/config.yaml`` into Pydantic models so the rest of
the code gets validated, autocompleted config objects instead of raw dicts.

Secrets are resolved with :func:`get_secret`, which prefers environment variables
locally — keys are never
hardcoded.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.twin.scoring import MobilityWeights

# Project root = two levels up from this file (src/config.py -> project/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# Load a local .env (if present) into os.environ so keys defined there are visible to
# get_secret() below. Runs once at import, before get_secret is ever called. Existing
# env vars win (override=False); a missing file or missing python-dotenv is a no-op,
# so deployments that inject real env vars / Streamlit secrets are unaffected.
try:  # noqa: SIM105
    from dotenv import load_dotenv  # noqa: PLC0415 — optional convenience dependency.

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # noqa: BLE001 — env vars still work without dotenv.
    pass


class LatLon(BaseModel):
    """A latitude/longitude pair."""

    lat: float
    lon: float


class BBox(BaseModel):
    """A geographic bounding box (used for the TomTom incidents feed)."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float


class CorridorConfig(BaseModel):
    """Static definition of one modelled corridor."""

    id: str
    name: str
    center: LatLon
    start: LatLon | None = None
    end: LatLon | None = None
    radius_m: int = 2000
    length_km: float = 1.0
    free_flow_speed_kmh: float = 40.0
    capacity_vph: float = 6000.0


class CityConfig(BaseModel):
    """City-level config: name, center and incidents bounding box."""

    name: str
    center: LatLon
    bbox: BBox


class ModelPaths(BaseModel):
    """Filesystem locations of the trained model + preprocessing artifacts."""

    traffic_model_path: str
    traffic_preprocessing_path: str
    risk_model_path: str
    risk_preprocessing_path: str

    def resolved(self) -> "ModelPaths":
        """Return a copy with paths resolved relative to the project root."""

        def _abs(p: str) -> str:
            path = Path(p)
            return str(path if path.is_absolute() else PROJECT_ROOT / path)

        return ModelPaths(
            traffic_model_path=_abs(self.traffic_model_path),
            traffic_preprocessing_path=_abs(self.traffic_preprocessing_path),
            risk_model_path=_abs(self.risk_model_path),
            risk_preprocessing_path=_abs(self.risk_preprocessing_path),
        )


class ApiConfig(BaseModel):
    """Optional FastAPI backend settings for dashboard API mode."""

    enabled: bool = False
    base_url: str = "http://localhost:6902"
    username: str = "dashboard"
    password: str = "dashboard"


class Endpoints(BaseModel):
    """External API endpoints (overridable for tests)."""

    open_meteo_current: str
    open_meteo_archive: str
    mappls_route_eta: str
    tomtom_flow: str
    tomtom_incidents: str


class CacheConfig(BaseModel):
    """Cache TTLs and request timeout (seconds)."""

    weather_ttl_s: int = 1800
    traffic_ttl_s: int = 90
    request_timeout_s: int = 10


class LLMConfig(BaseModel):
    """Settings for the optional "Ask the Twin" chat panel.

    Provider-agnostic: any OpenAI-compatible endpoint works (OpenRouter, Groq,
    OpenAI, Together, or a self-hosted base URL). The API key and base URL are
    resolved at runtime from secrets/presets — never stored here.
    """

    provider: str = "openrouter"  # openrouter | groq | openai | together | custom
    model: str = "meta-llama/llama-3.3-70b-instruct"
    base_url: str | None = None  # only needed for provider == "custom"
    temperature: float = 0.2
    max_tokens: int = 1024
    max_tool_steps: int = 4


class AppConfig(BaseModel):
    """Fully-parsed application configuration."""

    city: CityConfig
    corridors: list[CorridorConfig] = Field(default_factory=list)
    models: ModelPaths
    endpoints: Endpoints
    cache: CacheConfig = Field(default_factory=CacheConfig)
    mobility_weights: MobilityWeights = Field(default_factory=MobilityWeights)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate the YAML config into an :class:`AppConfig`.

    Args:
        path: Path to the YAML config file.

    Returns:
        Parsed, validated configuration.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    weights_raw = (raw.get("mobility") or {}).get("weights") or {}
    weights = MobilityWeights(
        congestion=float(weights_raw.get("congestion", 0.5)),
        risk=float(weights_raw.get("risk", 0.3)),
        weather=float(weights_raw.get("weather", 0.2)),
    )

    # API backend config: YAML values, then env overrides (handy for containers).
    api_raw: dict[str, Any] = dict(raw.get("api") or {})
    if (env_base := os.environ.get("API_BASE_URL")):
        api_raw["base_url"] = env_base
    if (env_enabled := os.environ.get("API_ENABLED")) is not None:
        api_raw["enabled"] = env_enabled.strip().lower() in {"1", "true", "yes", "on"}

    return AppConfig(
        city=CityConfig(**raw["city"]),
        corridors=[CorridorConfig(**c) for c in raw.get("corridors", [])],
        models=ModelPaths(**raw["models"]).resolved(),
        endpoints=Endpoints(**raw["endpoints"]),
        cache=CacheConfig(**raw.get("cache", {})),
        mobility_weights=weights,
        llm=LLMConfig(**(raw.get("llm") or {})),
        api=ApiConfig(**api_raw),
    )


@lru_cache(maxsize=8)
def get_secret(key: str, default: str | None = None) -> str | None:
    """Resolve a secret/API key.

    Resolution order:
        1. ``os.environ[key]``
        2. default / ``None``
        3. ``default``

    Args:
        key: Secret name, e.g. ``"MAPPLS_API_KEY"``.
        default: Value returned if the secret is not found anywhere.

    Returns:
        The secret value, or ``default`` if unset.
    """
    env_val = os.environ.get(key)
    if env_val:
        return env_val

    return default
