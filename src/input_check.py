"""
Input check step: before search, ask the LLM (one call) to normalize the
spelling of conditions/medications and flag any unusual combinations as
soft warnings. Never blocks or auto-changes the user's typed input --
callers decide whether to use the normalized version for search, and
warnings are purely informational.
"""

from pydantic import BaseModel

from llm_provider import generate_structured
from patient import Patient


class InputWarning(BaseModel):
    concern: str
    reason: str


class InputCheckResult(BaseModel):
    normalized_conditions: list[str]
    normalized_medications: list[str]
    interpreted_summary: str
    warnings: list[InputWarning]


SYSTEM_PROMPT = """You are a careful intake assistant reviewing a patient description before \
it's used to search for clinical trials. You do NOT give medical advice and you never block \
or rewrite the user's original input -- you only interpret it and flag things worth a second \
look.

Your job:
1. Correct obvious spelling/typo errors in the condition and medication names to their \
standard medical names (e.g. "diabeties" -> "diabetes", "albuteral" -> "albuterol"). If a \
name is already correct, or you're not confident what it should be, keep it as given. Only \
fix spelling -- never add specificity the patient didn't give (e.g. "diabetes" must stay \
"diabetes", NOT become "type 1 diabetes" or "type 2 diabetes", even if one type is more \
common or more likely).
2. Write one short sentence summarizing how you interpreted the patient — the "Interpreted \
as" line a user would see.
3. Flag any of the following as a soft warning (not an error, just a note worth a second look):
   - A medication that is unusual or contraindicated for the patient's stated sex or age \
(e.g. a medication specific to one sex given to a patient of the other sex)
   - A medication with no condition in the list it would normally treat
   - A condition stated ambiguously in a way that matters for trial matching (e.g. \
"diabetes" without specifying type 1 or type 2)
   Only flag things a careful clinician would actually raise an eyebrow at — don't invent \
warnings for normal, unremarkable combinations. Return an empty warnings list if nothing \
stands out."""


def check_patient_input(patient: Patient) -> InputCheckResult:
    user_message = f"""Patient as entered:
Age: {patient.age}
Sex: {patient.sex}
Conditions: {', '.join(patient.conditions) or '(none given)'}
Medications: {', '.join(patient.medications) or '(none given)'}
Notes: {patient.notes or '(none)'}

Normalize the conditions and medications, write the interpreted summary, and list any warnings."""

    return generate_structured(SYSTEM_PROMPT, user_message, InputCheckResult)
