"""
Runs the input-check step (src/input_check.py) against 5 hand-authored
patient cases, each with one planted issue (typo in a condition or
medication, an odd medication/sex combo, a medication with no matching
condition, or an ambiguous/missing condition type), and reports how many
were flagged correctly.

Usage: uv run python eval/run_input_check_eval.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from input_check import check_patient_input  # noqa: E402
from patient import Patient  # noqa: E402

CASES_PATH = Path(__file__).parent / "input_check_cases.json"


def main():
    with open(CASES_PATH) as f:
        cases = json.load(f)["cases"]

    correct = 0
    print(f"Running {len(cases)} input-check case(s)\n")

    for case in cases:
        patient = Patient(**case["patient"])
        result = check_patient_input(patient)

        normalized_text = " ".join(result.normalized_conditions + result.normalized_medications).lower()
        has_warning = len(result.warnings) > 0

        checks = []
        passed = True

        expect_contains = case.get("expect_normalized_contains")
        if expect_contains:
            found = expect_contains.lower() in normalized_text
            checks.append(f"normalization {'OK' if found else 'MISSING'} (expected '{expect_contains}' in {result.normalized_conditions + result.normalized_medications})")
            passed = passed and found

        expect_excludes = case.get("expect_normalized_excludes") or []
        for excluded in expect_excludes:
            found = excluded.lower() in normalized_text
            checks.append(f"non-inference {'OK' if not found else 'FAILED'} ('{excluded}' {'absent' if not found else 'present but should not be'})")
            passed = passed and not found

        expect_warning = case["expect_warning"]
        warning_ok = has_warning == expect_warning
        checks.append(
            f"warning {'OK' if warning_ok else 'WRONG'} "
            f"(expected {'a warning' if expect_warning else 'no warning'}, got {len(result.warnings)})"
        )
        passed = passed and warning_ok

        if passed:
            correct += 1
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {case['id']} ({case['issue_type']})")
        for c in checks:
            print(f"    {c}")
        if result.warnings:
            for w in result.warnings:
                print(f"    warning: {w.concern} — {w.reason}")
        print()

    print(f"{correct}/{len(cases)} cases flagged correctly")


if __name__ == "__main__":
    main()
