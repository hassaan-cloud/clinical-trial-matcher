"""
Uses an LLM to judge each eligibility rule for a trial against a patient
description, returning a MET / NOT_MET / UNKNOWN verdict with a one-line
reason per rule. All rules for a trial are judged in a single call (to
stay well within free-tier rate limits), and output is validated with
Pydantic. The actual LLM call is delegated to llm_provider.py, so this
file doesn't care whether Gemini or Claude is answering.
"""

from typing import Literal

from pydantic import BaseModel, Field

from llm_provider import generate_structured
from patient import Patient
from rules import split_criteria_into_rules


class RuleVerdict(BaseModel):
    rule_text: str
    rule_type: Literal["inclusion", "exclusion"]
    verdict: Literal["MET", "NOT_MET", "UNKNOWN"]
    reason: str = Field(..., description="One-line explanation for the verdict")


class TrialEligibilityResult(BaseModel):
    verdicts: list[RuleVerdict]


SYSTEM_PROMPT = """You are helping screen a patient against a clinical trial's eligibility \
criteria, for a research prototype (not a medical decision tool).

For each rule given, decide:
- MET: the patient description clearly satisfies this rule
- NOT_MET: the patient description clearly violates this rule
- UNKNOWN: the patient description doesn't give enough information to tell

Give a one-line reason for each verdict, referencing the patient detail you used \
(or noting what's missing, for UNKNOWN)."""


def check_trial_eligibility(trial: dict, patient: Patient) -> list[RuleVerdict]:
    """
    Splits the trial's eligibility criteria into rules and asks the LLM to
    judge each one against the patient, in a single call. Returns one
    RuleVerdict per rule.
    """
    rules = split_criteria_into_rules(trial.get("eligibility_criteria"))
    if not rules:
        return []

    rules_block = "\n".join(
        f"{i + 1}. [{r['type']}] {r['text']}" for i, r in enumerate(rules)
    )

    user_message = f"""Patient:
{patient.to_search_text()}

Eligibility rules to judge, in order:
{rules_block}

Return one verdict per rule, in the same order, with the exact rule_text and rule_type \
copied from above."""

    result = generate_structured(SYSTEM_PROMPT, user_message, TrialEligibilityResult)
    return result.verdicts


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
