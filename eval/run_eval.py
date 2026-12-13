"""
Evaluates retrieval quality: for each test patient case, checks whether the
known-correct trial IDs show up in the top 5 / top 20 / top 50 search
results, and reports recall@5, recall@20, recall@50 averaged across all
cases (and per difficulty).

Usage:
    uv run python eval/run_eval.py                      # uses eval/test_cases.json
    uv run python eval/run_eval.py path/to/cases.json
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

# search_trials.py and patient.py live in src/, which isn't a package —
# add it to sys.path so this script (in eval/) can import from it directly.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from patient import Patient  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from search_trials import search_trials  # noqa: E402

DEFAULT_CASES_PATH = Path(__file__).parent / "test_cases.json"


class TestCase(BaseModel):
    id: str
    difficulty: Literal["easy", "tricky", "edge"] | None = None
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


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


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
    recalls_at_50 = []
    by_difficulty_r5 = defaultdict(list)
    by_difficulty_r20 = defaultdict(list)
    by_difficulty_r50 = defaultdict(list)

    print(f"Running {len(test_file.cases)} test case(s) from {cases_path}\n")

    for case in test_file.cases:
        if not case.expected_trial_ids:
            print(f"[{case.id}] skipped: empty expected_trial_ids would always score recall=0.0")
            continue

        retrieved = search_trials(
            case.patient.to_search_text(),
            n_results=50,
            patient_age=case.patient.age,
            patient_sex=case.patient.sex,
        )
        retrieved_ids = [r["nct_id"] for r in retrieved]

        r5 = recall_at_k(case.expected_trial_ids, retrieved_ids, k=5)
        r20 = recall_at_k(case.expected_trial_ids, retrieved_ids, k=20)
        r50 = recall_at_k(case.expected_trial_ids, retrieved_ids, k=50)
        recalls_at_5.append(r5)
        recalls_at_20.append(r20)
        recalls_at_50.append(r50)
        if case.difficulty:
            by_difficulty_r5[case.difficulty].append(r5)
            by_difficulty_r20[case.difficulty].append(r20)
            by_difficulty_r50[case.difficulty].append(r50)

        tag = f" ({case.difficulty})" if case.difficulty else ""
        print(f"[{case.id}]{tag} recall@5={r5:.2f}  recall@20={r20:.2f}  recall@50={r50:.2f}")
        missed = set(case.expected_trial_ids) - set(retrieved_ids[:50])
        if missed:
            print(f"    missed entirely from top 50: {sorted(missed)}")

    print(f"\nMean recall@5:  {_mean(recalls_at_5):.3f}")
    print(f"Mean recall@20: {_mean(recalls_at_20):.3f}")
    print(f"Mean recall@50: {_mean(recalls_at_50):.3f}")

    if by_difficulty_r5:
        print("\nBy difficulty:")
        for difficulty in ["easy", "tricky", "edge"]:
            if difficulty not in by_difficulty_r5:
                continue
            n = len(by_difficulty_r5[difficulty])
            print(
                f"  {difficulty:<7} (n={n:>2})  "
                f"recall@5={_mean(by_difficulty_r5[difficulty]):.3f}  "
                f"recall@20={_mean(by_difficulty_r20[difficulty]):.3f}  "
                f"recall@50={_mean(by_difficulty_r50[difficulty]):.3f}"
            )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CASES_PATH
    run_eval(path)
