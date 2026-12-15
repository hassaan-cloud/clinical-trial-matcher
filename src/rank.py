"""
Ranks candidate trials for a patient: hard-filters by age/sex, checks
eligibility rules via the LLM, scores each trial, and returns the best
matches with per-rule reasons attached.
"""

import json
from pathlib import Path
from typing import Callable

from eligibility_checker import RuleVerdict, check_trials_eligibility
from eligibility_filter import passes_hard_filter
from patient import Patient
from search_trials import search_trials

MAX_TRIALS_TO_CHECK = 20  # batched eligibility checking makes checking all retrieved candidates cheap

DATA_PATH = Path(__file__).parent.parent / "data" / "trials.json"

_trials_by_id = None


def _get_trial_by_id(nct_id: str) -> dict:
    """Chroma's metadata is flattened for storage and drops the full eligibility
    criteria text, so we look the full trial record up from the source JSON."""
    global _trials_by_id
    if _trials_by_id is None:
        with open(DATA_PATH) as f:
            _trials_by_id = {t["nct_id"]: t for t in json.load(f)}
    return _trials_by_id[nct_id]


class RankedTrial:
    def __init__(self, trial_meta: dict, verdicts: list[RuleVerdict], score: float, disqualified: bool):
        self.trial_meta = trial_meta
        self.verdicts = verdicts
        self.score = score
        self.disqualified = disqualified


def blocks_patient(v: RuleVerdict) -> bool:
    """
    The LLM only answers the polarity-free question "does this statement
    describe the patient?" (YES/NO/UNKNOWN) -- whether that's good or bad
    news is computed here, not by the LLM: an inclusion rule blocks when
    the patient does NOT match it (answer=NO), an exclusion rule blocks
    when the patient DOES match it (answer=YES). UNKNOWN never blocks.
    """
    if v.rule_type == "inclusion":
        return v.answer == "NO"
    return v.answer == "YES"  # exclusion


def score_verdicts(verdicts: list[RuleVerdict]) -> tuple[float, bool]:
    """
    Returns (score, disqualified).

    Disqualified if any rule blocks_patient() (see above). Otherwise,
    score rewards rules the patient clearly clears and penalizes UNKNOWN
    answers lightly (uncertainty is worse than a clear match, but not as
    bad as a known failure).
    """
    disqualified = any(blocks_patient(v) for v in verdicts)

    score = 0.0
    for v in verdicts:
        if v.answer == "UNKNOWN":
            score -= 0.25
        elif not blocks_patient(v):
            score += 1.0 if v.rule_type == "inclusion" else 0.5

    return score, disqualified


def rank_trials_for_patient(
    patient: Patient,
    n_results: int = 20,
    top_n: int = 5,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[RankedTrial], bool]:
    """
    Full pipeline: semantic search -> hard filter -> batched LLM eligibility
    check -> score -> sort. Returns (ranked, degraded):
      - ranked: the top_n best matches (disqualified trials are sorted
        last, but still returned if there's nothing else to show)
      - degraded: True if the LLM provider was unavailable for any trial
        (rate-limited/overloaded past retries, including the fallback
        model) — those trials are still returned, with empty verdicts,
        rather than the whole search failing.
    progress_callback(done, total), if given, reports eligibility checking
    progress (e.g. to drive a Streamlit progress bar).
    """
    candidates = search_trials(
        patient.to_search_text(),
        n_results=n_results,
        patient_age=patient.age,
        patient_sex=patient.sex,
    )

    full_trials = [_get_trial_by_id(c["nct_id"]) for c in candidates]
    eligible_for_check = [t for t in full_trials if passes_hard_filter(t, patient)][
        :MAX_TRIALS_TO_CHECK
    ]

    verdicts_by_id, degraded = check_trials_eligibility(
        eligible_for_check, patient, progress_callback=progress_callback
    )

    ranked = []
    for trial in eligible_for_check:
        verdicts = verdicts_by_id.get(trial["nct_id"], [])
        score, disqualified = score_verdicts(verdicts)
        ranked.append(RankedTrial(trial, verdicts, score, disqualified))

    ranked.sort(key=lambda r: (r.disqualified, -r.score))
    return ranked[:top_n], degraded


def summarize_disqualifying_reasons(ranked: list[RankedTrial], top_n: int = 3) -> list[str]:
    """
    Returns up to top_n of the most common disqualifying rule texts across
    `ranked` (rules where blocks_patient() is true) — used when no trial
    in the list is a clear match, to summarize *why*.
    """
    from collections import Counter

    counts = Counter()
    for r in ranked:
        for v in r.verdicts:
            if blocks_patient(v):
                counts[v.rule_text] += 1
    return [text for text, _ in counts.most_common(top_n)]
