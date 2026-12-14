"""
Splits a trial's free-text eligibility criteria into individual rules,
each tagged as inclusion or exclusion, so they can be checked one at a time.
"""

import re

_BULLET_RE = re.compile(r"^\s*[\*\-•]\s*|^\s*\d+[\.\)]\s*")

# Administrative rules (consent, willingness/ability to comply) are near-
# universal across trials, never meaningfully judgeable from a patient
# description, and just add noise to both the LLM call and the UI — so
# they're filtered out before either sees them, rather than being checked
# and showing up as permanent UNKNOWNs.
_ADMINISTRATIVE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"informed consent",
        r"written consent",
        r"signed and dated",
        r"voluntarily (?:consent|signed)",
        r"personal information agreement",
        r"willing (?:and able )?to comply",
        r"able to comply",
        r"able to understand",
        r"cooperative in the execution",
        r"follow study procedures",
        r"attend all (?:study |scheduled )?visits",
        r"available for the duration of the study",
        r"motivated and willing",
        r"participate (?:in the study )?until (?:its |the )?completion",
        r"agree(?:s|d)? to (?:take part|participate)",
        r"willing to (?:take part|participate)",
        r"consent to participate",
        r"expresses? interest in participating",
    ]
]


def _is_administrative_rule(text: str) -> bool:
    return any(p.search(text) for p in _ADMINISTRATIVE_PATTERNS)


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
            if text and not _is_administrative_rule(text):
                rules.append({"text": text, "type": current_type})
        # Non-bulleted lines (e.g. wrapped continuation text) are dropped —
        # ClinicalTrials.gov criteria are reliably bullet-per-rule in practice.

    return rules
