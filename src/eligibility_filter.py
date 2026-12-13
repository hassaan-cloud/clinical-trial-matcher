"""
Hard filters: age and sex are unambiguous eligibility rules stated directly
in the trial metadata, so we check them in plain Python instead of spending
an LLM call on them. Only trials that pass this filter go on to Claude.
"""

import re

from patient import Patient

_AGE_RE = re.compile(r"(\d+)\s*(Year|Month|Week|Day)s?", re.IGNORECASE)

_UNIT_TO_YEARS = {
    "year": 1.0,
    "month": 1 / 12,
    "week": 1 / 52,
    "day": 1 / 365,
}


def _parse_age_to_years(age_str: str | None) -> float | None:
    """Parse strings like '18 Years' or '6 Months' into a float number of years."""
    if not age_str:
        return None
    match = _AGE_RE.search(age_str)
    if not match:
        return None
    value, unit = match.groups()
    return float(value) * _UNIT_TO_YEARS[unit.lower()]


def passes_hard_filter(trial: dict, patient: Patient) -> bool:
    """
    Returns False if the trial's stated age range or sex restriction
    excludes this patient outright.
    """
    min_age = _parse_age_to_years(trial.get("minimum_age"))
    if min_age is not None and patient.age < min_age:
        return False

    max_age = _parse_age_to_years(trial.get("maximum_age"))
    if max_age is not None and patient.age > max_age:
        return False

    sex = (trial.get("sex") or "ALL").upper()
    if sex == "MALE" and patient.sex != "male":
        return False
    if sex == "FEMALE" and patient.sex != "female":
        return False

    return True
