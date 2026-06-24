"""Indian government vehicle registration portal client — VAHAN / Parivahan.

Provides multiple strategies to look up vehicle details by registration number:
    1. Official Parivahan RC search (may require CAPTCHA — works on some endpoints)
    2. Airtable cross-reference (vehicles already in the local database)
    3. Mock/demo data for development and fallback

Usage:
    client = VahanClient(airtable_client=..., airtable_config=...)
    details = client.lookup("KA01AB1234")
    # returns VehicleDetails or None
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

# Official Parivahan RC search endpoint
PARIVAHAN_RC_URL = "https://vahan.parivahan.gov.in/nrservices/faces/user/searchstatus.xhtml"
PARIVAHAN_API_URL = "https://vahan.parivahan.gov.in/nrservices/"

# Cache file for previously looked-up vehicles
CACHE_FILE = Path(__file__).resolve().parent / "_vahan_cache.json"


@dataclass
class VehicleDetails:
    """Complete vehicle details from government portal or Airtable."""

    registration_number: str
    owner_name: str | None = None
    registration_date: str | None = None
    manufacturer: str | None = None
    model_name: str | None = None
    manufacturing_year: int | None = None
    fuel_type: str | None = None
    cubic_capacity_cc: float | None = None
    vehicle_class: str | None = None
    body_type: str | None = None
    color: str | None = None
    engine_number: str | None = None
    chassis_number: str | None = None
    insurance_expiry: str | None = None
    puc_expiry: str | None = None
    fitness_expiry: str | None = None
    tax_status: str | None = None
    permit_status: str | None = None
    noc_details: str | None = None
    blacklist_status: str | None = None
    source: str = "unknown"
    looked_up_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def is_valid(self) -> bool:
        return bool(self.registration_number)


# --------------------------------------------------------------------------- #
# Demo / mock data
# --------------------------------------------------------------------------- #
_DEMO_VEHICLES: dict[str, dict[str, Any]] = {
    "KA01AB1234": {
        "owner_name": "Ramesh Kumar",
        "registration_date": "2020-03-15",
        "manufacturer": "Maruti Suzuki",
        "model_name": "Swift Dzire",
        "manufacturing_year": 2020,
        "fuel_type": "Petrol",
        "cubic_capacity_cc": 1197.0,
        "vehicle_class": "LMV",
        "color": "White",
        "insurance_expiry": "2025-09-14",
        "puc_expiry": "2025-06-30",
        "fitness_expiry": "2030-03-14",
        "tax_status": "Paid upto 2025",
    },
    "DL8CAF4321": {
        "owner_name": "Priya Sharma",
        "registration_date": "2022-07-01",
        "manufacturer": "Hyundai",
        "model_name": "Creta",
        "manufacturing_year": 2022,
        "fuel_type": "Diesel",
        "cubic_capacity_cc": 1493.0,
        "vehicle_class": "LMV",
        "color": "Red",
        "insurance_expiry": "2025-12-31",
        "puc_expiry": "2025-08-15",
        "fitness_expiry": "2032-06-30",
        "tax_status": "Paid upto 2026",
    },
    "MH12DE1433": {
        "owner_name": "Amit Patel",
        "registration_date": "2019-11-20",
        "manufacturer": "Toyota",
        "model_name": "Innova Crysta",
        "manufacturing_year": 2019,
        "fuel_type": "Diesel",
        "cubic_capacity_cc": 2494.0,
        "vehicle_class": "LMV",
        "color": "Silver",
        "insurance_expiry": "2025-05-10",
        "puc_expiry": "2025-04-01",
        "fitness_expiry": "2029-11-19",
        "tax_status": "Paid upto 2025",
    },
    "GJ01XY5678": {
        "owner_name": "Sneha Desai",
        "registration_date": "2023-01-05",
        "manufacturer": "Tata Motors",
        "model_name": "Nexon EV",
        "manufacturing_year": 2023,
        "fuel_type": "Electric",
        "cubic_capacity_cc": 0.0,
        "vehicle_class": "LMV",
        "color": "Blue",
        "insurance_expiry": "2026-01-04",
        "puc_expiry": "2025-12-31",
        "fitness_expiry": "2033-01-04",
        "tax_status": "Paid upto 2028",
    },
    "TN01CD9012": {
        "owner_name": "Karthik Rajan",
        "registration_date": "2018-06-12",
        "manufacturer": "Bajaj Auto",
        "model_name": "Pulsar 150",
        "manufacturing_year": 2018,
        "fuel_type": "Petrol",
        "cubic_capacity_cc": 149.0,
        "vehicle_class": "MCWG",
        "color": "Black",
        "insurance_expiry": "2025-09-30",
        "puc_expiry": "2025-05-20",
        "fitness_expiry": "2026-06-11",
        "tax_status": "Paid upto 2025",
    },
}


class VahanClient:
    """Client for Indian vehicle registration data lookup.

    Strategy priority:
        1. Official Parivahan API (if accessible)
        2. Local cache file
        3. Airtable cross-reference
        4. Demo/mock data

    Args:
        airtable_client: Optional Airtable client for cross-reference.
        airtable_config: Optional System B config for Airtable table names.
        cache_path: Path to local JSON cache file.
        timeout_s: HTTP request timeout.
    """

    def __init__(
        self,
        airtable_client=None,
        airtable_config=None,
        cache_path: str | Path | None = None,
        timeout_s: int = 10,
    ) -> None:
        self._airtable_client = airtable_client
        self._airtable_config = airtable_config
        self._timeout_s = timeout_s
        self._cache: dict[str, dict[str, Any]] = {}
        self._cache_path = Path(cache_path) if cache_path else CACHE_FILE
        self._load_cache()

    def _load_cache(self) -> None:
        if self._cache_path.exists():
            try:
                raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
                self._cache = raw.get("vehicles", {})
                logger.info("Loaded %d cached vehicle lookups", len(self._cache))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Failed to load VAHAN cache: %s", exc)

    def _save_cache(self) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps({"vehicles": self._cache}, indent=2, default=str),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Failed to save VAHAN cache: %s", exc)

    def lookup(self, registration: str) -> VehicleDetails | None:
        """Look up vehicle details by Indian registration number.

        Tries strategies in order: Parivahan API → cache → Airtable → demo.

        Returns:
            VehicleDetails if found, ``None`` otherwise.
        """
        reg = registration.upper().replace(" ", "").replace("-", "")

        # 1. Check cache
        if reg in self._cache:
            logger.info("Cache hit for %s", reg)
            cached = dict(self._cache[reg])
            cached.pop("source", None)
            return VehicleDetails(**cached, source="cache")

        # 2. Try official API
        details = self._try_parivahan_api(reg)
        if details:
            self._cache[reg] = _details_to_dict(details)
            self._save_cache()
            return details

        # 3. Try Airtable
        details = self._try_airtable(reg)
        if details:
            self._cache[reg] = _details_to_dict(details)
            self._save_cache()
            return details

        # 4. Try demo data
        details = self._try_demo(reg)
        if details:
            self._cache[reg] = _details_to_dict(details)
            self._save_cache()
            return details

        logger.info("No data found for %s", reg)
        return None

    def lookup_batch(self, registrations: list[str]) -> dict[str, VehicleDetails | None]:
        """Look up multiple vehicles. Returns dict of reg → details."""
        return {reg: self.lookup(reg) for reg in registrations}

    def _try_parivahan_api(self, reg: str) -> VehicleDetails | None:
        """Attempt to fetch vehicle details from official Parivahan API.

        Uses a simple HTTP request — may fail due to CAPTCHA or session requirements.
        """
        try:
            # Try the search API endpoint
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json, text/plain, */*",
                "Referer": PARIVAHAN_RC_URL,
            }
            params = {"regn_no": reg}
            resp = requests.get(
                f"{PARIVAHAN_API_URL}services/vehicleInfo",
                params=params,
                headers=headers,
                timeout=self._timeout_s,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "SUCCESS" and data.get("data"):
                    return _parse_parivahan_response(reg, data["data"])
            logger.debug("Parivahan API returned status %s for %s", resp.status_code, reg)
        except requests.RequestException as exc:
            logger.debug("Parivahan API request failed for %s: %s", reg, exc)
        return None

    def _try_airtable(self, reg: str) -> VehicleDetails | None:
        """Cross-reference registration number against Airtable vehicles."""
        if not self._airtable_client or not self._airtable_client.is_configured:
            return None
        if not self._airtable_config:
            return None

        try:
            table = self._airtable_config.table("vehicles")
            records = self._airtable_client.list_records(table)
            for rec in records:
                fields = rec.get("fields", {})
                for key in ("Registration Number", "registration_number", "reg_no"):
                    raw = fields.get(key, "")
                    if raw and raw.upper().replace(" ", "").replace("-", "") == reg:
                        return _airtable_to_details(reg, fields)
        except Exception as exc:
            logger.debug("Airtable lookup failed for %s: %s", reg, exc)
        return None

    def _try_demo(self, reg: str) -> VehicleDetails | None:
        """Check demo/mock data."""
        for plate, data in _DEMO_VEHICLES.items():
            if plate.upper().replace(" ", "").replace("-", "") == reg:
                logger.info("Demo data hit for %s", reg)
                return VehicleDetails(**data, registration_number=reg, source="demo")
        return None


# --------------------------------------------------------------------------- #
# Response parsers
# --------------------------------------------------------------------------- #


def _parse_parivahan_response(reg: str, data: dict[str, Any]) -> VehicleDetails:
    """Parse Parivahan API JSON response into VehicleDetails."""
    return VehicleDetails(
        registration_number=reg,
        owner_name=data.get("owner_name"),
        registration_date=data.get("registration_date"),
        manufacturer=data.get("maker"),
        model_name=data.get("model"),
        manufacturing_year=_safe_int(data.get("manufacturing_year")),
        fuel_type=data.get("fuel_type"),
        cubic_capacity_cc=_safe_float(data.get("cubic_capacity")),
        vehicle_class=data.get("vehicle_class"),
        color=data.get("color"),
        engine_number=data.get("engine_no"),
        chassis_number=data.get("chassis_no"),
        insurance_expiry=data.get("insurance_expiry"),
        puc_expiry=data.get("puc_expiry"),
        fitness_expiry=data.get("fitness_expiry"),
        tax_status=data.get("tax_status"),
        source="parivahan",
    )


def _airtable_to_details(reg: str, fields: dict[str, Any]) -> VehicleDetails:
    """Map Airtable fields to VehicleDetails."""
    from system_b.core.schemas import VEHICLE_FIELD_MAP
    inverse = {v: k for k, v in VEHICLE_FIELD_MAP.items()}
    mapped: dict[str, Any] = {"registration_number": reg, "source": "airtable"}
    for display, value in fields.items():
        key = inverse.get(display)
        if key:
            mapped[key] = value
    return VehicleDetails(**{k: v for k, v in mapped.items() if k in VehicleDetails.__dataclass_fields__})


def _safe_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _safe_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _details_to_dict(d: VehicleDetails) -> dict[str, Any]:
    """Serialize VehicleDetails to a JSON-compatible dict."""
    return {k: str(v) if isinstance(v, date | datetime) else v for k, v in d.__dict__.items()}
