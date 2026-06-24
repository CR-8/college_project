"""Pydantic v2 schemas + Airtable field maps for System B.

These mirror the **actual** Airtable base (``appFMmuPOa5LqFsD0``): two tables,
``Vehicles`` and ``Usage Logs``. There is no separate service-history table — servicing
data lives on the usage logs, which link to vehicles by Airtable *record id* (not
registration number). The ``*_FIELD_MAP`` dicts translate Airtable display-name columns
to our canonical ``snake_case`` keys; edit the right-hand side if your base changes.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from system_b.core.validation import (
    is_valid_mobile,
    is_valid_registration,
    normalize_mobile,
    normalize_registration,
    parse_date,
)


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class FuelType(str, Enum):
    """Allowed fuel types (matches the base's Fuel Type single-select, plus LPG)."""

    PETROL = "Petrol"
    DIESEL = "Diesel"
    CNG = "CNG"
    LPG = "LPG"
    ELECTRIC = "Electric"
    HYBRID = "Hybrid"

    @classmethod
    def coerce(cls, value: Any) -> "FuelType | None":
        if value in (None, ""):
            return None
        if isinstance(value, cls):
            return value
        key = " ".join(str(value).strip().lower().split())
        for m in cls:
            if m.value.lower() == key:
                return m
        return None


class HealthStatus(str, Enum):
    """Vehicle health classes (the classifier target)."""

    GOOD = "GOOD"
    NEEDS_SERVICE = "NEEDS_SERVICE"
    CRITICAL = "CRITICAL"


# Map the base's messy Vehicle Condition single-select onto the 3 canonical classes.
_CONDITION_NORMALISE: dict[str, str] = {
    "good": HealthStatus.GOOD.value,
    "needs-service": HealthStatus.NEEDS_SERVICE.value,
    "needs service": HealthStatus.NEEDS_SERVICE.value,
    "needs attention": HealthStatus.NEEDS_SERVICE.value,
    "fair": HealthStatus.NEEDS_SERVICE.value,
    "critical": HealthStatus.CRITICAL.value,
}


def normalize_condition(value: Any) -> str | None:
    """Normalise a raw Vehicle Condition string to GOOD/NEEDS_SERVICE/CRITICAL or None."""
    if value in (None, ""):
        return None
    return _CONDITION_NORMALISE.get(" ".join(str(value).strip().lower().split()))


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
class Vehicle(BaseModel):
    """A registered vehicle (the ``Vehicles`` table)."""

    model_config = ConfigDict(str_strip_whitespace=True, use_enum_values=True)

    registration_number: str
    airtable_id: str | None = None
    owner_name: str | None = None
    owner_mobile: str | None = None
    registration_date: date | None = None
    vehicle_category: str | None = None
    vehicle_type: str | None = None
    rto: str | None = None
    manufacturer: str | None = None
    model_name: str | None = None
    manufacturing_year: int | None = None
    fuel_type: FuelType | None = None
    cubic_capacity_cc: float | None = None
    seating_capacity: int | None = None
    color: str | None = None
    fitness_certificate_expiry: date | None = None
    puc_expiry_date: date | None = None
    insurance_expiry_date: date | None = None
    insurance_type: str | None = None
    road_tax_status: str | None = None
    hypothecation: str | None = None
    lender_name: str | None = None
    permit_expiry: date | None = None

    @field_validator("registration_number", mode="before")
    @classmethod
    def _check_registration(cls, v: Any) -> str:
        if not is_valid_registration(v):
            raise ValueError(f"Invalid Indian registration number: {v!r}")
        return normalize_registration(v)

    @field_validator("owner_mobile", mode="before")
    @classmethod
    def _check_mobile(cls, v: Any) -> str | None:
        if v in (None, ""):
            return None
        if not is_valid_mobile(v):
            raise ValueError(f"Invalid mobile number: {v!r}")
        return normalize_mobile(v)

    @field_validator("fuel_type", mode="before")
    @classmethod
    def _coerce_fuel(cls, v: Any) -> Any:
        return FuelType.coerce(v)

    @field_validator("manufacturing_year", "seating_capacity", mode="before")
    @classmethod
    def _coerce_int(cls, v: Any) -> int | None:
        if v in (None, ""):
            return None
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return None

    @field_validator(
        "registration_date",
        "fitness_certificate_expiry",
        "puc_expiry_date",
        "insurance_expiry_date",
        "permit_expiry",
        mode="before",
    )
    @classmethod
    def _parse_dates(cls, v: Any) -> date | None:
        return parse_date(v)


class UsageLog(BaseModel):
    """A periodic usage + condition reading (the ``Usage Logs`` table).

    Links to a vehicle by Airtable record id via :attr:`vehicle_link_ids`; the repository
    resolves that to :attr:`registration_number` after loading both tables.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    log_id: str | None = None
    airtable_id: str | None = None
    vehicle_link_ids: list[str] | None = None
    registration_number: str | None = None
    log_date: date | None = None
    odometer_reading: float | None = None
    distance_travelled: float | None = None
    average_speed: float | None = None
    fuel_consumed: float | None = None
    last_servicing_date: date | None = None
    servicing_odometer: float | None = None
    reported_issues: list[str] | None = None
    vehicle_condition: str | None = None

    @field_validator("vehicle_link_ids", "reported_issues", mode="before")
    @classmethod
    def _as_list(cls, v: Any) -> list[str] | None:
        if v in (None, ""):
            return None
        return list(v) if isinstance(v, (list, tuple)) else [str(v)]

    @field_validator("log_id", mode="before")
    @classmethod
    def _stringify_id(cls, v: Any) -> str | None:
        return None if v in (None, "") else str(v)

    @field_validator("log_date", "last_servicing_date", mode="before")
    @classmethod
    def _parse_dates(cls, v: Any) -> date | None:
        return parse_date(v)


# --------------------------------------------------------------------------- #
# Airtable field maps: canonical snake_case key -> Airtable display-name column.
# --------------------------------------------------------------------------- #
VEHICLE_FIELD_MAP: dict[str, str] = {
    "registration_number": "Registration Number",
    "owner_name": "Owner Name",
    "owner_mobile": "Owner Contact",
    "registration_date": "Registration Date",
    "vehicle_category": "Vehicle Category",
    "vehicle_type": "Vehicle Type",
    "rto": "Registering RTO",
    "manufacturer": "Maker",
    "model_name": "Model",
    "manufacturing_year": "Manufacturing Year",
    "fuel_type": "Fuel Type",
    "cubic_capacity_cc": "Cubic Capacity (cc)",
    "seating_capacity": "Seating Capacity",
    "color": "Color",
    "fitness_certificate_expiry": "Fitness Certificate Validity Date",
    "puc_expiry_date": "PUC Certificate Validity Date",
    "insurance_expiry_date": "Insurance Validity Date",
    "insurance_type": "Insurance Type",
    "road_tax_status": "Road Tax Status",
    "hypothecation": "Hypothecation",
    "lender_name": "Lender Name",
    "permit_expiry": "Permit Validity Date",
}

USAGE_FIELD_MAP: dict[str, str] = {
    "log_id": "Log ID",
    "vehicle_link_ids": "Vehicle",
    "log_date": "Log Date",
    "odometer_reading": "Odometer Reading (km)",
    "distance_travelled": "Trip Distance (km)",
    "average_speed": "Average Speed (km/h)",
    "fuel_consumed": "Fuel Used (litres)",
    "last_servicing_date": "Last Servicing Date",
    "servicing_odometer": "Servicing Odometer (km)",
    "reported_issues": "Reported Issues",
    "vehicle_condition": "Vehicle Condition",
}


def map_airtable_record(fields: dict[str, Any], field_map: dict[str, str]) -> dict[str, Any]:
    """Translate an Airtable ``fields`` dict into canonical snake_case keys."""
    inverse = {display: key for key, display in field_map.items()}
    out: dict[str, Any] = {}
    for display, value in fields.items():
        key = inverse.get(display)
        if key is not None:
            out[key] = value
    return out
