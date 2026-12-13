"""
Splits a trial's free-text eligibility criteria into individual rules,
each tagged as inclusion or exclusion, so they can be checked one at a time.
"""

import re

_BULLET_RE = re.compile(r"^\s*[\*\-•]\s*|^\s*\d+[\.\)]\s*")


def split_criteria_into_rules(criteria_text: str | None) -> list[dict]:
    """
    ClinicalTrials.gov criteria text looks like:

        Inclusion Criteria:

        * Age 18 years or older
        * Diagnosis of X

        Exclusion Criteria:

        * Pregnant

    Returns a list of {"text": "...", "type": "inclusion" | "exclusion"}.
    """
    if not criteria_text:
        return []

    rules = []
    current_type = "inclusion"  # default section if no header appears yet

    for line in criteria_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        lowered = stripped.lower().rstrip(":")
        if lowered == "inclusion criteria":
            current_type = "inclusion"
            continue
        if lowered == "exclusion criteria":
            current_type = "exclusion"
            continue

        if _BULLET_RE.match(stripped):
            text = _BULLET_RE.sub("", stripped).strip()
            if text:
                rules.append({"text": text, "type": current_type})
        # Non-bulleted lines (e.g. wrapped continuation text) are dropped —
        # ClinicalTrials.gov criteria are reliably bullet-per-rule in practice.

    return rules
