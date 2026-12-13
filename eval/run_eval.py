"""
Evaluates retrieval quality: for each test patient case, checks whether the
known-correct trial IDs show up in the top 5 / top 20 search results, and
reports recall@5 and recall@20 averaged across all cases.

Usage:
    uv run python eval/run_eval.py                      # uses eval/test_cases.json
    uv run python eval/run_eval.py path/to/cases.json
"""

import json
import sys
from pathlib import Path

# search_trials.py and patient.py live in src/, which isn't a package —
# add it to sys.path so this script (in eval/) can import from it directly.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from patient import Patient  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from search_trials import search_trials  # noqa: E402

DEFAULT_CASES_PATH = Path(__file__).parent / "test_cases.json"


class TestCase(BaseModel):
    id: str
    patient: Patient
    expected_trial_ids: list[str]


class TestCaseFile(BaseModel):
    cases: list[TestCase]


def recall_at_k(expected_ids: list[str], retrieved_ids: list[str], k: int) -> float:
    """Fraction of expected trial IDs that appear in the top k retrieved results."""
    if not expected_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for eid in expected_ids if eid in top_k)
    return hits / len(expected_ids)


def run_eval(cases_path: Path) -> None:
    if not cases_path.exists():
        print(f"No test cases found at {cases_path}")
        print(f"Copy eval/test_cases.example.json to {cases_path.name} and fill in real cases.")
        return

    with open(cases_path) as f:
        test_file = TestCaseFile.model_validate(json.load(f))

    if not test_file.cases:
        print("Test case file has no cases.")
        return

    recalls_at_5 = []
    recalls_at_20 = []

    print(f"Running {len(test_file.cases)} test case(s) from {cases_path}\n")

    for case in test_file.cases:
        retrieved = search_trials(case.patient.to_search_text(), n_results=20)
        retrieved_ids = [r["nct_id"] for r in retrieved]

        r5 = recall_at_k(case.expected_trial_ids, retrieved_ids, k=5)
        r20 = recall_at_k(case.expected_trial_ids, retrieved_ids, k=20)
        recalls_at_5.append(r5)
        recalls_at_20.append(r20)

        print(f"[{case.id}] recall@5={r5:.2f}  recall@20={r20:.2f}")
        missed = set(case.expected_trial_ids) - set(retrieved_ids[:20])
        if missed:
            print(f"    missed entirely from top 20: {sorted(missed)}")

    mean_r5 = sum(recalls_at_5) / len(recalls_at_5)
    mean_r20 = sum(recalls_at_20) / len(recalls_at_20)

    print(f"\nMean recall@5:  {mean_r5:.3f}")
    print(f"Mean recall@20: {mean_r20:.3f}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CASES_PATH
    run_eval(path)
