"""Minimal Airtable REST client (read + optional write) built on ``requests``.

No third-party Airtable SDK — just the documented REST API, so the only dependency is
``requests`` (already used by System A). Handles pagination via the ``offset`` cursor
and surfaces auth/HTTP errors as :class:`AirtableError`. The Personal Access Token is
passed in by the caller (resolved from env/secrets), never read or stored here.
"""

from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

# Airtable enforces ~5 req/s per base and can briefly return 429/403/5xx; retry those.
_RETRY_STATUS = {403, 429, 500, 502, 503}
_MAX_ATTEMPTS = 4


class AirtableError(RuntimeError):
    """Raised when an Airtable request fails (auth, HTTP, or network)."""


class AirtableClient:
    """Thin typed wrapper over the Airtable v0 REST API for one base."""

    def __init__(
        self,
        *,
        base_id: str,
        token: str | None,
        api_url: str = "https://api.airtable.com/v0",
        timeout_s: int = 15,
        page_size: int = 100,
    ) -> None:
        """Create the client.

        Args:
            base_id: Airtable base id (e.g. ``appFMmuPOa5LqFsD0``).
            token: Personal Access Token, or ``None`` to leave the client unconfigured.
            api_url: API root URL.
            timeout_s: Per-request timeout in seconds.
            page_size: Records per page (max 100 per Airtable).
        """
        self._base_id = base_id
        self._token = token
        self._api_url = api_url.rstrip("/")
        self._timeout_s = timeout_s
        self._page_size = min(max(page_size, 1), 100)

    @property
    def is_configured(self) -> bool:
        """True if a token is present (otherwise reads must use the fallback)."""
        return bool(self._token)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}

    def _table_url(self, table_name: str) -> str:
        return f"{self._api_url}/{self._base_id}/{quote(table_name)}"

    def _request(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> requests.Response:
        """Make an HTTP request with exponential-backoff retry for transient errors.

        Retries on ``_RETRY_STATUS`` codes and :class:`requests.RequestException`.
        Non-retryable client errors (4xx outside the retry set) raise immediately.
        """
        last_exc: Exception | None = None
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                resp = requests.request(method, url, **kwargs)
                # Non-retryable client errors → bail immediately via special wrapper.
                if resp.status_code in (401, 404):
                    raise AirtableError(
                        f"Airtable {resp.status_code} on {url}"
                    )
                if resp.status_code in _RETRY_STATUS:
                    if attempt < _MAX_ATTEMPTS:
                        wait = 0.5 * (2 ** (attempt - 1))
                        logger.warning(
                            "Airtable %s %s — attempt %d/%d, retrying in %.1fs",
                            resp.status_code, url, attempt, _MAX_ATTEMPTS, wait,
                        )
                        time.sleep(wait)
                        continue
                resp.raise_for_status()
                return resp
            except AirtableError:
                raise
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < _MAX_ATTEMPTS:
                    wait = 0.5 * (2 ** (attempt - 1))
                    logger.warning(
                        "Airtable request failed (%s) — attempt %d/%d, retrying in %.1fs",
                        exc, attempt, _MAX_ATTEMPTS, wait,
                    )
                    time.sleep(wait)
                    continue
                raise AirtableError(str(exc)) from exc

        # Exhausted retries — re-raise the last exception.
        raise AirtableError(str(last_exc)) from last_exc  # pragma: no cover

    def list_records(self, table_name: str) -> list[dict[str, Any]]:
        """Fetch all records from a table, following pagination.

        Args:
            table_name: Display name of the Airtable table.

        Returns:
            A list of raw record dicts (``{"id", "createdTime", "fields"}``).

        Raises:
            AirtableError: If the client is unconfigured or a request fails.
        """
        if not self.is_configured:
            raise AirtableError("Airtable client has no token; cannot read records.")

        url = self._table_url(table_name)
        records: list[dict[str, Any]] = []
        params: dict[str, Any] = {"pageSize": self._page_size}
        try:
            while True:
                resp = self._request(
                    "GET", url, headers=self._headers(), params=params, timeout=self._timeout_s
                )
                payload = resp.json()
                records.extend(payload.get("records", []))
                offset = payload.get("offset")
                if not offset:
                    break
                params["offset"] = offset
        except AirtableError:
            raise
        except requests.RequestException as exc:
            raise AirtableError(f"Airtable request failed for {table_name!r}: {exc}") from exc

        logger.info("Fetched %d records from Airtable table %r", len(records), table_name)
        return records

    def create_record(self, table_name: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Create one record (used by tooling/seeding; the forms are the main path).

        Args:
            table_name: Display name of the table.
            fields: Airtable-keyed field values (display names).

        Returns:
            The created record dict.

        Raises:
            AirtableError: If the client is unconfigured or the request fails.
        """
        if not self.is_configured:
            raise AirtableError("Airtable client has no token; cannot create records.")
        try:
            resp = self._request(
                "POST",
                self._table_url(table_name),
                headers=self._headers(),
                json={"fields": fields, "typecast": True},
                timeout=self._timeout_s,
            )
            return resp.json()
        except AirtableError:
            raise
        except requests.RequestException as exc:
            raise AirtableError(f"Airtable create failed for {table_name!r}: {exc}") from exc
