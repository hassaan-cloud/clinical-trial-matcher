"""
Step 5 smoke test: runs the real Gemini eligibility check on the top 20
retrieved trials for 5 representative test cases (100 LLM calls total).
Verifies every call returns Pydantic-validated JSON (an exception means it
didn't), and reports a summary so a human can spot-check that clearly
wrong-disease trials get NOT_MET rather than a false MET.

Usage: uv run python eval/eligibility_smoke.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eligibility_checker import check_trial_eligibility  # noqa: E402
from eligibility_filter import passes_hard_filter  # noqa: E402
from patient import Patient  # noqa: E402
from search_trials import search_trials  # noqa: E402

CASES_PATH = Path(__file__).parent / "test_cases.json"
DATA_PATH = Path(__file__).parent.parent / "data" / "trials.json"

SAMPLE_CASE_IDS = [
    "diabetes_easy_01",
    "breastcancer_tricky_01",
    "asthma_easy_01",
    "diabetes_edge_03",  # multi-match case
    "breastcancer_edge_03",  # multi-match case
]

SECONDS_BETWEEN_CALLS = 2.0


def main():
    with open(CASES_PATH) as f:
        all_cases = {c["id"]: c for c in json.load(f)["cases"]}
    with open(DATA_PATH) as f:
        trials_by_id = {t["nct_id"]: t for t in json.load(f)}

    failures = []
    total_calls = 0
    total_rules_checked = 0

    for case_id in SAMPLE_CASE_IDS:
        case = all_cases[case_id]
        patient = Patient(**case["patient"])
        print(f"\n{'=' * 70}\n{case_id} (patient: {patient.age}{patient.sex[0]}, "
              f"{', '.join(patient.conditions) or 'no conditions listed'})")

        candidates = search_trials(
            patient.to_search_text(), n_results=20, patient_age=patient.age, patient_sex=patient.sex
        )
        print(f"  retrieved {len(candidates)} candidates")

        for i, candidate in enumerate(candidates):
            nct_id = candidate["nct_id"]
            trial = trials_by_id.get(nct_id)
            if trial is None:
                failures.append((case_id, nct_id, "not found in data/trials.json"))
                continue
            if not passes_hard_filter(trial, patient):
                print(f"  [{nct_id}] skipped: fails age/sex hard filter (shouldn't happen post-retrieval-filter)")
                continue

            try:
                verdicts = check_trial_eligibility(trial, patient)
                total_calls += 1
                total_rules_checked += len(verdicts)

                is_expected_match = nct_id in case["expected_trial_ids"]
                disease_mismatch = trial["searched_condition"] not in (
                    "type 2 diabetes" if "diabetes" in case_id else
                    "breast cancer" if "breastcancer" in case_id else
                    "asthma"
                )
                flag = ""
                if disease_mismatch:
                    inclusion_verdicts = [v for v in verdicts if v.rule_type == "inclusion"]
                    all_met = inclusion_verdicts and all(v.verdict == "MET" for v in inclusion_verdicts)
                    flag = " <-- WRONG-CONDITION TRIAL ALL INCLUSION RULES MET (check this)" if all_met else ""

                tag = "EXPECTED" if is_expected_match else ("MISMATCH" if disease_mismatch else "")
                print(f"  [{i+1:2}] {nct_id} ({len(verdicts)} rules) {tag}{flag}")

            except Exception as e:
                failures.append((case_id, nct_id, f"{type(e).__name__}: {e}"))
                print(f"  [{i+1:2}] {nct_id} FAILED: {type(e).__name__}: {e}")

            if i < len(candidates) - 1:
                time.sleep(SECONDS_BETWEEN_CALLS)

    print(f"\n{'=' * 70}")
    print(f"Total successful eligibility calls: {total_calls}")
    print(f"Total rule verdicts collected: {total_rules_checked}")
    print(f"Failures: {len(failures)}")
    for case_id, nct_id, err in failures:
        print(f"  [{case_id}] {nct_id}: {err}")


if __name__ == "__main__":
    main()
