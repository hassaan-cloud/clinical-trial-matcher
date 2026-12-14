"""
Smoke test for 503 resilience: forces fake 503 ServerErrors from the Gemini
client (no real API calls) and verifies:
  1. Exponential backoff (2s, 4s, 8s) retries the primary model.
  2. After the primary model's retries are exhausted, the fallback model
     (GEMINI_FALLBACK_MODEL) is tried — and succeeds if it would in reality.
  3. If BOTH primary and fallback exhaust retries, check_trials_eligibility
     degrades gracefully (empty verdicts, degraded=True) instead of raising,
     and rank_trials_for_patient still returns ranked trials.

Usage: uv run python eval/smoke_503_resilience.py
"""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import llm_provider  # noqa: E402
from eligibility_checker import check_trials_eligibility  # noqa: E402
from google.genai.errors import ServerError  # noqa: E402
from patient import Patient  # noqa: E402


def make_fake_503():
    return ServerError(
        503,
        {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}},
        None,
    )


def make_fake_genai_client(fail_models: set[str], success_json: str):
    """Returns a fake genai.Client whose generate_content() raises a fake 503
    for any model name in fail_models, and otherwise returns success_json."""

    def generate_content(model, contents, config):
        if model in fail_models:
            raise make_fake_503()
        response = MagicMock()
        response.text = success_json
        return response

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = generate_content
    return fake_client


SAMPLE_TRIAL = {
    "nct_id": "NCT00000001",
    "title": "Fake Trial",
    "eligibility_criteria": "Inclusion Criteria:\n* Age 18 years or older\n",
}
SAMPLE_PATIENT = Patient(age=50, sex="female", conditions=["type 2 diabetes"])

SUCCESS_JSON = (
    '{"trial_verdicts": [{"nct_id": "NCT00000001", "verdicts": '
    '[{"rule_text": "Age 18 years or older", "rule_type": "inclusion", '
    '"verdict": "MET", "reason": "Patient is 50."}]}]}'
)


def test_fallback_succeeds():
    """Primary model always 503s; fallback model succeeds."""
    print("=== Test 1: primary 503s, fallback succeeds ===")
    fake_client = make_fake_genai_client(
        fail_models={llm_provider.GEMINI_MODEL}, success_json=SUCCESS_JSON
    )

    call_log = []
    original_sleep = time.sleep
    with patch("time.sleep", lambda s: call_log.append(s)), \
         patch("google.genai.Client", return_value=fake_client):
        result = llm_provider._generate_with_gemini(
            "system", "user", __import__("eligibility_checker").BatchEligibilityResult
        )

    print(f"  backoff delays observed: {call_log}")
    assert call_log == [2.0, 4.0, 8.0], f"expected exponential 2/4/8s backoff, got {call_log}"
    assert result.trial_verdicts[0].nct_id == "NCT00000001"
    print("  PASS: exponential backoff was 2s/4s/8s, then fallback model succeeded\n")


def test_both_fail_degrades_gracefully():
    """Both primary and fallback 503 forever; check_trials_eligibility must not raise."""
    print("=== Test 2: primary AND fallback both 503 — must degrade, not crash ===")
    fake_client = make_fake_genai_client(
        fail_models={llm_provider.GEMINI_MODEL, llm_provider.GEMINI_FALLBACK_MODEL},
        success_json=SUCCESS_JSON,
    )

    with patch("time.sleep", lambda s: None), \
         patch("google.genai.Client", return_value=fake_client):
        results, degraded = check_trials_eligibility([SAMPLE_TRIAL], SAMPLE_PATIENT)

    print(f"  degraded={degraded}, results={results}")
    assert degraded is True
    assert results["NCT00000001"] == []
    print("  PASS: no exception raised; degraded=True; trial got empty verdicts\n")


def test_rank_trials_survives_total_failure():
    """rank_trials_for_patient must still return ranked trials when eligibility is down."""
    print("=== Test 3: rank_trials_for_patient survives total LLM outage ===")
    import rank

    fake_client = make_fake_genai_client(
        fail_models={llm_provider.GEMINI_MODEL, llm_provider.GEMINI_FALLBACK_MODEL},
        success_json=SUCCESS_JSON,
    )

    with patch("time.sleep", lambda s: None), \
         patch("google.genai.Client", return_value=fake_client):
        ranked, degraded = rank.rank_trials_for_patient(SAMPLE_PATIENT, n_results=5, top_n=3)

    print(f"  degraded={degraded}, got {len(ranked)} ranked trials")
    assert degraded is True
    assert len(ranked) > 0, "should still return trials ranked by retrieval, even with no eligibility data"
    for r in ranked:
        assert r.verdicts == []
    print("  PASS: trials still returned, ranked by relevance only\n")


if __name__ == "__main__":
    test_fallback_succeeds()
    test_both_fail_degrades_gracefully()
    test_rank_trials_survives_total_failure()
    print("All 503-resilience smoke tests passed.")
