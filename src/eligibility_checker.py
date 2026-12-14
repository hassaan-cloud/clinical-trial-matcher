"""
Uses an LLM to judge each eligibility rule for a trial against a patient
description, returning a MET / NOT_MET / UNKNOWN verdict with a one-line
reason per rule. Output is validated with Pydantic.

Trials are judged in batches (several trials per LLM call, not one call per
trial) to stay well under free-tier rate limits, and verdicts are cached on
disk per (patient, nct_id, model) so re-checking a trial already judged for
this patient costs nothing. If the LLM provider is unavailable (rate-limited
or overloaded past its retry budget, including the fallback model), affected
trials get empty verdicts rather than raising — callers get a `degraded`
flag so they can show a "not checked" state instead of crashing. The actual
LLM call is delegated to llm_provider.py, so this file doesn't care whether
Gemini or Claude is answering.
"""

from typing import Callable, Literal

from pydantic import BaseModel, Field

import eligibility_cache
from llm_provider import LLMProviderUnavailable, current_model_tag, generate_structured
from patient import Patient
from rules import split_criteria_into_rules

BATCH_SIZE = 5  # trials judged per LLM call


class RuleVerdict(BaseModel):
    rule_text: str
    rule_type: Literal["inclusion", "exclusion"]
    verdict: Literal["MET", "NOT_MET", "UNKNOWN"]
    reason: str = Field(..., description="One-line explanation for the verdict")


class TrialVerdicts(BaseModel):
    nct_id: str
    verdicts: list[RuleVerdict]


class BatchEligibilityResult(BaseModel):
    trial_verdicts: list[TrialVerdicts]


SYSTEM_PROMPT = """You are helping screen a patient against several clinical trials' eligibility \
criteria, for a research prototype (not a medical decision tool).

For each rule given, decide:
- MET: the patient description clearly satisfies this rule
- NOT_MET: the patient description clearly violates this rule
- UNKNOWN: the patient description doesn't give enough information to tell

Never infer or assume a detail that isn't explicitly stated. If a rule depends on a \
specific fact the patient description doesn't give — e.g. a condition subtype (such as \
diabetes type 1 vs. type 2), a lab value, a duration, or a prior treatment history — the \
verdict MUST be UNKNOWN, even if one subtype seems more likely or more common than \
another. Only use MET or NOT_MET when the description directly states the relevant fact.

Give a one-line reason for each verdict, referencing the patient detail you used \
(or noting what's missing, for UNKNOWN).

You will be given multiple trials, each labeled with its nct_id. Return one \
TrialVerdicts entry per trial, with the nct_id copied exactly, in the same \
order as given."""


def _build_batch_prompt(patient: Patient, trials_with_rules: list[tuple[str, list[dict]]]) -> str:
    trial_blocks = []
    for nct_id, rules in trials_with_rules:
        rules_block = "\n".join(f"  {i + 1}. [{r['type']}] {r['text']}" for i, r in enumerate(rules))
        trial_blocks.append(f"=== Trial {nct_id} ===\n{rules_block}")

    return f"""Patient:
{patient.to_search_text()}

Judge eligibility for each of the following {len(trials_with_rules)} trial(s). For each \
trial, return its nct_id exactly as given, and one verdict per rule in the same order, \
with the exact rule_text and rule_type copied from the rule list.

{chr(10).join(trial_blocks)}"""


def _check_batch(
    trials: list[dict], patient: Patient
) -> tuple[dict[str, list[RuleVerdict]], set[str]]:
    """
    Judges a small batch of trials (<= BATCH_SIZE) in a single LLM call.
    Returns (results, failed_nct_ids) — trials with no criteria text land
    straight in `results` with an empty (genuinely correct) verdict list;
    trials the LLM call covered land in `results` too; trials the call
    couldn't cover because the provider is unavailable land in
    `failed_nct_ids` instead, so the caller knows not to cache them as if
    "no verdicts" were a real answer.
    """
    results: dict[str, list[RuleVerdict]] = {}
    trials_with_rules = []
    for trial in trials:
        rules = split_criteria_into_rules(trial.get("eligibility_criteria"))
        if rules:
            trials_with_rules.append((trial["nct_id"], rules))
        else:
            results[trial["nct_id"]] = []

    if not trials_with_rules:
        return results, set()

    user_message = _build_batch_prompt(patient, trials_with_rules)
    try:
        result = generate_structured(SYSTEM_PROMPT, user_message, BatchEligibilityResult)
        for tv in result.trial_verdicts:
            results[tv.nct_id] = tv.verdicts
        return results, set()
    except LLMProviderUnavailable:
        return results, {nct_id for nct_id, _ in trials_with_rules}


def check_trials_eligibility(
    trials: list[dict],
    patient: Patient,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, list[RuleVerdict]], bool]:
    """
    Judges eligibility for multiple trials against one patient. Trials
    already cached for this (patient, model) are reused for free; the rest
    are judged BATCH_SIZE at a time per LLM call. progress_callback(done,
    total), if given, is called after each batch with counts over `trials`.

    Returns (results, degraded) — degraded is True if any batch couldn't be
    judged because the LLM provider was unavailable (those trials get an
    empty verdict list rather than being dropped or raising).
    """
    model_tag = current_model_tag()
    patient_json = patient.model_dump_json()

    results: dict[str, list[RuleVerdict]] = {}
    to_fetch: list[dict] = []
    degraded = False

    for trial in trials:
        nct_id = trial["nct_id"]
        cached = eligibility_cache.get(patient_json, nct_id, model_tag)
        if cached is not None:
            results[nct_id] = [RuleVerdict.model_validate(v) for v in cached]
        else:
            to_fetch.append(trial)

    if progress_callback:
        progress_callback(len(results), len(trials))

    for i in range(0, len(to_fetch), BATCH_SIZE):
        batch = to_fetch[i : i + BATCH_SIZE]
        batch_results, failed_ids = _check_batch(batch, patient)
        if failed_ids:
            degraded = True

        for trial in batch:
            nct_id = trial["nct_id"]
            if nct_id in failed_ids:
                results[nct_id] = []
                continue
            verdicts = batch_results.get(nct_id, [])
            results[nct_id] = verdicts
            # Only cache real outcomes — a failure isn't "this trial has no rules".
            eligibility_cache.set(
                patient_json, nct_id, model_tag, [v.model_dump() for v in verdicts]
            )

        if progress_callback:
            progress_callback(len(results), len(trials))

    return results, degraded


def check_trial_eligibility(trial: dict, patient: Patient) -> list[RuleVerdict]:
    """Single-trial convenience wrapper around check_trials_eligibility."""
    results, _degraded = check_trials_eligibility([trial], patient)
    return results.get(trial["nct_id"], [])


if __name__ == "__main__":
    import json
    from pathlib import Path

    data_path = Path(__file__).parent.parent / "data" / "trials.json"
    trials = json.load(open(data_path))
    sample_trial = next(t for t in trials if t.get("eligibility_criteria"))

    sample_patient = Patient(
        age=55,
        sex="female",
        conditions=["type 2 diabetes"],
        medications=["metformin"],
        notes="Not pregnant, no history of pancreatitis",
    )

    print(f"Trial: {sample_trial['title']}\n")
    for verdict in check_trial_eligibility(sample_trial, sample_patient):
        print(f"[{verdict.verdict}] ({verdict.rule_type}) {verdict.rule_text}")
        print(f"   reason: {verdict.reason}\n")
