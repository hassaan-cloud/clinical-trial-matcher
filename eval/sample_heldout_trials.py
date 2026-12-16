"""
Picks the source trials for the held-out test set with a fixed random seed,
so the selection is reproducible and not hand-picked.

Rules:
- never a trial already used in eval/test_cases.json (the dev set)
- 22 trials per condition (type 2 diabetes, breast cancer, asthma)
- skip trials with very short or very long criteria text (too little to
  write a patient from, or too long to author a case from by hand)
- skip healthy-volunteer studies (this app matches patients)

Usage:
    uv run python eval/sample_heldout_trials.py
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent
SEED = 20261217
PER_CONDITION = 22
CONDITIONS = ["type 2 diabetes", "breast cancer", "asthma"]


def main() -> None:
    trials = json.loads((ROOT / "data" / "trials.json").read_text())
    dev_cases = json.loads((ROOT / "eval" / "test_cases.json").read_text())["cases"]
    dev_ids = {tid for c in dev_cases for tid in c["expected_trial_ids"]}

    rng = random.Random(SEED)
    picked = []
    for condition in CONDITIONS:
        pool = [
            t
            for t in trials
            if t["searched_condition"] == condition
            and t["nct_id"] not in dev_ids
            and not t.get("healthy_volunteers")
            and 300 <= len(t.get("eligibility_criteria") or "") <= 3500
        ]
        pool.sort(key=lambda t: t["nct_id"])  # stable order before shuffling
        rng.shuffle(pool)
        picked.extend(pool[:PER_CONDITION])
        print(f"{condition}: pool={len(pool)}, picked={PER_CONDITION}")

    for t in picked:
        print(t["searched_condition"], t["nct_id"])


if __name__ == "__main__":
    main()
