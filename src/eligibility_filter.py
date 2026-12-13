"""
Hard filters: age and sex are unambiguous eligibility rules stated directly
in the trial metadata, so we check them in plain Python instead of spending
an LLM call on them. Only trials that pass this filter go on to Claude.
"""

from age_utils import parse_age_to_years
from patient import Patient


def passes_hard_filter(trial: dict, patient: Patient) -> bool:
    """
    Returns False if the trial's stated age range or sex restriction
    excludes this patient outright.
    """
    min_age = parse_age_to_years(trial.get("minimum_age"))
    if min_age is not None and patient.age < min_age:
        return False

    max_age = parse_age_to_years(trial.get("maximum_age"))
    if max_age is not None and patient.age > max_age:
        return False

    sex = (trial.get("sex") or "ALL").upper()
    if sex == "MALE" and patient.sex != "male":
        return False
    if sex == "FEMALE" and patient.sex != "female":
        return False

    return True
