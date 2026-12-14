"""
Generates up to 3 follow-up questions that would resolve the most UNKNOWN
eligibility verdicts across the top-ranked trials, via a single LLM call.
"""

from pydantic import BaseModel

from llm_provider import generate_structured

MAX_QUESTIONS = 3


class FollowUpQuestion(BaseModel):
    question: str
    rationale: str


class FollowUpResult(BaseModel):
    questions: list[FollowUpQuestion]


SYSTEM_PROMPT = """You are helping a patient fill in gaps in their clinical trial eligibility \
profile. You will be given a list of eligibility rules that couldn't be judged because the \
patient's description didn't mention the relevant detail.

Propose up to 3 short, plain-language follow-up questions a patient could easily answer (no \
medical jargon) that would together resolve as many of these unresolved rules as possible. \
Combine related rules into one question where it makes sense (e.g. several rules about \
diabetes type, duration, or control could become one question). Order questions by how many \
rules they would help resolve, most first."""


def generate_followup_questions(unknown_rule_texts: list[str]) -> list[FollowUpQuestion]:
    if not unknown_rule_texts:
        return []

    deduped = sorted(set(unknown_rule_texts))
    rules_block = "\n".join(f"- {r}" for r in deduped)
    user_message = f"""Unresolved eligibility rules (verdict was UNKNOWN):
{rules_block}

Propose up to {MAX_QUESTIONS} follow-up questions."""

    result = generate_structured(SYSTEM_PROMPT, user_message, FollowUpResult)
    return result.questions[:MAX_QUESTIONS]
