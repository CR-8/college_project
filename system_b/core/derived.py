"""Derived vehicle metrics and rule-based health scoring.

Pure functions over primitive values (dates, numbers) so they can be reused by the
Pydantic schemas, the repository cleaning step, the ML feature builders and the rule-
based fallback used when no trained classifier is available. No external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from system_b.core.validation import parse_date

# Health status labels (kept in sync with schemas.HealthStatus / the classifier).
GOOD = "GOOD"
NEEDS_SERVICE = "NEEDS_SERVICE"
CRITICAL = "CRITICAL"

DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class HealthThresholds:
    """Tunable cut-offs for the rule-based health classifier (mirrors config)."""

    service_overdue_ratio: float = 1.0
    critical_overdue_ratio: float = 1.5
    compliance_warn_days: int = 30
    high_odometer_km: float = 150_000.0
    old_vehicle_years: float = 15.0


def _days_between(later: date | None, earlier: date | None) -> int | None:
    """Whole days from ``earlier`` to ``later`` (``None`` if either is missing)."""
    if later is None or earlier is None:
        return None
    return (later - earlier).days


def vehicle_age_days(registration_date: Any, *, today: date | None = None) -> int | None:
    """Age of the vehicle in whole days since registration."""
    return _days_between(today or date.today(), parse_date(registration_date))


def vehicle_age_years(registration_date: Any, *, today: date | None = None) -> float | None:
    """Age of the vehicle in years (days / 365.25), rounded to 2 dp."""
    days = vehicle_age_days(registration_date, today=today)
    return round(days / DAYS_PER_YEAR, 2) if days is not None else None


def days_since(when: Any, *, today: date | None = None) -> int | None:
    """Whole days elapsed since ``when`` (e.g. last service date)."""
    return _days_between(today or date.today(), parse_date(when))


def remaining_days(expiry: Any, *, today: date | None = None) -> int | None:
    """Days remaining until ``expiry`` (negative if already expired)."""
    return _days_between(parse_date(expiry), today or date.today())


def compliance_state(
    expiry: Any, *, today: date | None = None, warn_days: int = 30
) -> str:
    """Classify a compliance item as ``valid`` / ``expiring`` / ``expired`` / ``unknown``."""
    rem = remaining_days(expiry, today=today)
    if rem is None:
        return "unknown"
    if rem < 0:
        return "expired"
    if rem < warn_days:
        return "expiring"
    return "valid"


def compute_derived_fields(
    record: dict[str, Any], *, today: date | None = None, warn_days: int = 30
) -> dict[str, Any]:
    """Compute all derived vehicle fields from a cleaned record dict.

    Args:
        record: A vehicle record keyed by canonical snake_case field names.
        today: Reference date (defaults to ``date.today()``); injectable for tests.
        warn_days: Threshold (days) for the ``*_state`` compliance labels.

    Returns:
        A dict of derived fields (ages, days-since-service, remaining compliance days
        and per-item compliance states). Missing inputs yield ``None`` values.
    """
    today = today or date.today()
    return {
        "vehicle_age_days": vehicle_age_days(record.get("registration_date"), today=today),
        "vehicle_age_years": vehicle_age_years(record.get("registration_date"), today=today),
        "days_since_last_service": days_since(record.get("last_service_date"), today=today),
        "remaining_insurance_days": remaining_days(record.get("insurance_expiry_date"), today=today),
        "remaining_puc_days": remaining_days(record.get("puc_expiry_date"), today=today),
        "remaining_fitness_days": remaining_days(record.get("fitness_certificate_expiry"), today=today),
        "remaining_permit_days": remaining_days(record.get("permit_expiry"), today=today),
        "insurance_state": compliance_state(
            record.get("insurance_expiry_date"), today=today, warn_days=warn_days
        ),
        "puc_state": compliance_state(
            record.get("puc_expiry_date"), today=today, warn_days=warn_days
        ),
        "fitness_state": compliance_state(
            record.get("fitness_certificate_expiry"), today=today, warn_days=warn_days
        ),
        "permit_state": compliance_state(
            record.get("permit_expiry"), today=today, warn_days=warn_days
        ),
    }


def service_overdue_ratio(
    days_since_service: float | None, service_frequency_days: float | None
) -> float | None:
    """Ratio of elapsed service interval to the recommended interval (>=1 is overdue)."""
    if days_since_service is None or not service_frequency_days:
        return None
    return round(days_since_service / float(service_frequency_days), 3)


def rule_based_health(
    *,
    age_years: float | None,
    odometer_km: float | None,
    days_since_service: float | None,
    service_frequency_days: float | None,
    remaining_insurance_days: float | None = None,
    remaining_puc_days: float | None = None,
    thresholds: HealthThresholds | None = None,
) -> str:
    """Deterministic vehicle-health label used to seed labels and as an ML fallback.

    Combines service overdue-ness, age, odometer and compliance into a single
    ``GOOD`` / ``NEEDS_SERVICE`` / ``CRITICAL`` label. This both labels synthetic
    training data and serves as a transparent fallback when no model is loaded.
    """
    t = thresholds or HealthThresholds()
    ratio = service_overdue_ratio(days_since_service, service_frequency_days) or 0.0

    critical_signals = 0
    warn_signals = 0

    # Service interval.
    if ratio >= t.critical_overdue_ratio:
        critical_signals += 1
    elif ratio >= t.service_overdue_ratio:
        warn_signals += 1

    # Compliance lapses are serious.
    if remaining_insurance_days is not None and remaining_insurance_days < 0:
        critical_signals += 1
    if remaining_puc_days is not None and remaining_puc_days < 0:
        warn_signals += 1

    # Wear-and-tear signals.
    if odometer_km is not None and odometer_km >= t.high_odometer_km:
        warn_signals += 1
    if age_years is not None and age_years >= t.old_vehicle_years:
        warn_signals += 1

    if critical_signals >= 1 and (warn_signals + critical_signals) >= 2:
        return CRITICAL
    if critical_signals >= 1 or warn_signals >= 1:
        return NEEDS_SERVICE
    return GOOD
