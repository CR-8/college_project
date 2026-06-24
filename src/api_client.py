"""API client — Streamlit consumes FastAPI through this module.

Allows the dashboard to switch between direct service calls (legacy) and
the REST API (recommended for production deployment).

Usage:
    from src.api_client import APIClient
    client = APIClient(base_url="http://localhost:8000")
    client.authenticate("admin", "admin123")
    corridors = client.get_corridors()
"""

from __future__ import annotations

import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)


class APIClient:
    """Lightweight client for the CityTwin REST API."""

    def __init__(self, base_url: str = "http://localhost:8000", auth_token: str | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = auth_token

    # ------------------------------------------------------------------ #
    # Auth
    # ------------------------------------------------------------------ #
    def authenticate(self, username: str, password: str) -> str:
        resp = requests.post(f"{self._base_url}/auth/login", json={"username": username, "password": password})
        resp.raise_for_status()
        self._token = resp.json()["access_token"]
        return self._token

    def set_token(self, token: str) -> None:
        self._token = token

    # ------------------------------------------------------------------ #
    # Headers
    # ------------------------------------------------------------------ #
    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    def _get(self, path: str) -> Any:
        resp = requests.get(f"{self._base_url}{path}", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, data: dict[str, Any] = None) -> Any:
        resp = requests.post(f"{self._base_url}{path}", headers=self._headers(), json=data or {})
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------ #
    # Endpoints
    # ------------------------------------------------------------------ #
    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def get_corridors(self) -> list[dict[str, Any]]:
        return self._get("/corridors")

    def get_predictions(self, corridor_id: str | None = None) -> list[dict[str, Any]]:
        params = f"?corridor_id={corridor_id}" if corridor_id else ""
        return self._get(f"/predictions{params}")

    def get_risk(self, corridor_id: str | None = None) -> list[dict[str, Any]]:
        params = f"?corridor_id={corridor_id}" if corridor_id else ""
        return self._get(f"/risk{params}")

    def run_scenario(self, scenario: dict[str, Any]) -> dict[str, Any]:
        return self._post("/scenarios", scenario)

    def get_fleet(self) -> dict[str, Any]:
        return self._get("/fleet")
