"""Shared helper for parsing ClinicalTrials.gov age strings like '18 Years' or '6 Months'."""

import re

_AGE_RE = re.compile(r"(\d+)\s*(Year|Month|Week|Day)s?", re.IGNORECASE)

_UNIT_TO_YEARS = {
    "year": 1.0,
    "month": 1 / 12,
    "week": 1 / 52,
    "day": 1 / 365,
}


def parse_age_to_years(age_str: str | None) -> float | None:
    """Parse strings like '18 Years' or '6 Months' into a float number of years."""
    if not age_str:
        return None
    match = _AGE_RE.search(age_str)
    if not match:
        return None
    value, unit = match.groups()
    return float(value) * _UNIT_TO_YEARS[unit.lower()]
