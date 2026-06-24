"""Data-quality validation for System B (Indian vehicle records).

Pure, dependency-free predicates and normalisers used both by the Pydantic schemas
(:mod:`system_b.core.schemas`) and by the repository's cleaning step. Every function is
deterministic and side-effect free so it is trivially unit-testable.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

# --------------------------------------------------------------------------- #
# Registration numbers
# --------------------------------------------------------------------------- #
# Standard Indian plate: 2-letter state + 1-2 digit RTO + 1-3 letter series + 1-4 digit.
#   e.g. KA01AB1234, MH12DE1433, DL3CAB1234, KA01A1234
_STANDARD_REG = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$")
# Bharat (BH) series: 2-digit year + 'BH' + 4 digits + 1-2 letters. e.g. 22BH1234A.
_BH_REG = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")


def normalize_registration(value: Any) -> str:
    """Upper-case and strip spaces/hyphens from a registration number."""
    return re.sub(r"[\s\-]", "", str(value)).upper()


def is_valid_registration(value: Any) -> bool:
    """Return True if ``value`` is a plausible Indian registration number."""
    v = normalize_registration(value)
    return bool(_STANDARD_REG.match(v) or _BH_REG.match(v))


# --------------------------------------------------------------------------- #
# Mobile numbers
# --------------------------------------------------------------------------- #
_MOBILE = re.compile(r"^[6-9]\d{9}$")  # Indian mobile: 10 digits, starts 6-9.


def normalize_mobile(value: Any) -> str:
    """Strip spaces, hyphens and a leading +91/0 country/trunk prefix."""
    digits = re.sub(r"[\s\-()]", "", str(value))
    if digits.startswith("+91"):
        digits = digits[3:]
    elif digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    return digits


def is_valid_mobile(value: Any) -> bool:
    """Return True if ``value`` normalises to a valid 10-digit Indian mobile."""
    return bool(_MOBILE.match(normalize_mobile(value)))


# --------------------------------------------------------------------------- #
# Email
# --------------------------------------------------------------------------- #
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_valid_email(value: Any) -> bool:
    """Return True for a syntactically plausible email address."""
    return bool(_EMAIL.match(str(value).strip()))


# --------------------------------------------------------------------------- #
# Pincode
# --------------------------------------------------------------------------- #
_PINCODE = re.compile(r"^[1-9]\d{5}$")  # Indian PIN: 6 digits, no leading zero.


def is_valid_pincode(value: Any) -> bool:
    """Return True for a valid 6-digit Indian PIN code."""
    return bool(_PINCODE.match(re.sub(r"\s", "", str(value))))


# --------------------------------------------------------------------------- #
# Odometer
# --------------------------------------------------------------------------- #
def is_valid_odometer(value: Any, max_km: float = 1_000_000.0) -> bool:
    """Return True if ``value`` is a non-negative odometer reading within bounds."""
    try:
        km = float(value)
    except (TypeError, ValueError):
        return False
    return 0.0 <= km <= max_km


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%Y/%m/%d")


def parse_date(value: Any) -> date | None:
    """Best-effort parse of a value into a :class:`date`, or ``None``.

    Accepts ``date``/``datetime`` objects and common string formats (ISO first).
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    # Trim an ISO time component if present (Airtable returns ISO timestamps).
    text = text.replace("Z", "").split("T")[0]
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def is_valid_date(value: Any) -> bool:
    """Return True if ``value`` parses to a date."""
    return parse_date(value) is not None


def is_not_future(value: Any, *, today: date | None = None) -> bool:
    """Return True if ``value`` parses to a date that is not in the future."""
    d = parse_date(value)
    if d is None:
        return False
    return d <= (today or date.today())
