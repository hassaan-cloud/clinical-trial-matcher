"""
Step 5b/5c: measures how consistent Gemini's eligibility answers are
across repeated identical calls.

Step 5b measured MET/NOT_MET verdicts at temperature=1 (default) vs.
temperature=0, and found temperature=0 measured *worse* (see
eval/RESULTS.md) -- so temperature was reverted to the model default.
Step 5c re-measures after the real fix: the schema now asks a
polarity-free "does this statement describe the patient?" (YES/NO/
UNKNOWN) instead of MET/NOT_MET (which required the model to silently
flip polarity for exclusion rules), and `reason` is declared before
`answer` in RuleVerdict so the model writes its reasoning before
committing to an answer.

Scope: the 5 Step-5 cases (eligibility_smoke.py's SAMPLE_CASE_IDS), but
only their top 5 retrieved trials each (not the full top 20) — batched
eligibility checking means this is 1 LLM call per case per repeat (5
trials/call), so 5 cases x 3 repeats = 15 calls per condition run. This
is a reduced-scope measurement, not a full Step-5-equivalent sweep;
flagging that here so it isn't mistaken for full top-20 coverage.

Bypasses the on-disk cache entirely (calls the LLM directly, not through
check_trials_eligibility) so repeats are genuine fresh calls, not cache
hits, and doesn't touch cache/eligibility_cache.json.

Usage: .venv/bin/python3 -u eval/consistency_check.py
(NOT `uv run` -- if another `uv run ...` process is already running in
this project, e.g. the dev Streamlit server, `uv run` here will hang
indefinitely waiting on ~/.cache/uv/.lock; see RESULTS.md Step 5b.)
"""

import json
import os
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from eligibility_checker import (  # noqa: E402
    BatchEligibilityResult,
    SYSTEM_PROMPT,
    _build_batch_prompt,
    _merge_double_check,
)
from patient import Patient  # noqa: E402
from rules import split_criteria_into_rules  # noqa: E402
from search_trials import search_trials  # noqa: E402

CASES_PATH = Path(__file__).parent / "test_cases.json"
DATA_PATH = Path(__file__).parent.parent / "data" / "trials.json"

SAMPLE_CASE_IDS = [
    "diabetes_easy_01",
    "breastcancer_tricky_01",
    "asthma_easy_01",
    "diabetes_edge_03",
    "breastcancer_edge_03",
]

TRIALS_PER_CASE = 5  # batched into 1 call/case (BATCH_SIZE=5 in eligibility_checker.py)
REPEATS = 3
SECONDS_BETWEEN_CALLS = 3.0
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


MAX_RETRIES = 4
RETRY_BACKOFF_BASE_SECONDS = 3.0  # 3, 6, 12, 24


def _call_batch_raw(trials, patient, temperature=None, return_raw=False):
    """Direct Gemini call bypassing llm_provider.py and the
    eligibility_cache, so we can guarantee no cache hits across repeats.
    temperature=None omits the field entirely (model default), matching
    production llm_provider.py after the Step 5b revert. Retries transient
    429/503 with simple exponential backoff -- this script doesn't need
    llm_provider's fallback-model logic, just enough resilience to not
    die on one flaky call mid-run. return_raw=True returns the raw
    BatchEligibilityResult (needed to feed eligibility_checker's own
    _merge_double_check in Step 5d) instead of the nct_id->verdicts dict."""
    from google import genai
    from google.genai import types
    from google.genai.errors import ClientError, ServerError

    trials_with_rules = []
    for trial in trials:
        rules = split_criteria_into_rules(trial.get("eligibility_criteria"))
        if rules:
            trials_with_rules.append((trial["nct_id"], rules))
    if not trials_with_rules:
        return BatchEligibilityResult(trial_verdicts=[]) if return_raw else {}

    user_message = _build_batch_prompt(patient, trials_with_rules)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    config_kwargs = dict(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_json_schema=BatchEligibilityResult.model_json_schema(),
    )
    if temperature is not None:
        config_kwargs["temperature"] = temperature

    attempt = 0
    while True:
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            result = BatchEligibilityResult.model_validate_json(response.text)
            if return_raw:
                return result
            return {tv.nct_id: tv.verdicts for tv in result.trial_verdicts}
        except (ClientError, ServerError) as e:
            attempt += 1
            if attempt > MAX_RETRIES:
                raise
            delay = RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            print(f"    retry {attempt}/{MAX_RETRIES} after {type(e).__name__} (sleeping {delay:.0f}s)")
            time.sleep(delay)


def _pairwise_agreement(verdict_lists):
    """verdict_lists: list of verdict-strings, one per repeat, for the
    same (trial, rule). Returns (agree_pairs, total_pairs) over all
    C(len,2) pairs."""
    agree, total = 0, 0
    for a, b in combinations(verdict_lists, 2):
        total += 1
        if a == b:
            agree += 1
    return agree, total


def run_condition(label, temperature, cases, trials_by_id):
    print(f"\n{'=' * 70}\nCondition: {label} (temperature={temperature!r})\n{'=' * 70}")

    # rule_key -> list of verdict strings, one appended per repeat
    rule_verdicts = {}

    for case in cases:
        case_id = case["id"]
        patient = Patient(**case["patient"])
        candidates = search_trials(
            patient.to_search_text(), n_results=TRIALS_PER_CASE,
            patient_age=patient.age, patient_sex=patient.sex,
        )
        trials = [trials_by_id[c["nct_id"]] for c in candidates if c["nct_id"] in trials_by_id]
        print(f"\n{case_id}: {len(trials)} trials")

        for repeat in range(REPEATS):
            try:
                batch_results = _call_batch_raw(trials, patient, temperature)
            except Exception as e:
                print(f"  repeat {repeat + 1}/{REPEATS}: FAILED ({type(e).__name__}), skipping this repeat")
                time.sleep(SECONDS_BETWEEN_CALLS)
                continue
            for nct_id, verdicts in batch_results.items():
                for v in verdicts:
                    key = (case_id, nct_id, v.rule_type, v.rule_text)
                    rule_verdicts.setdefault(key, []).append(v.answer)
            print(f"  repeat {repeat + 1}/{REPEATS}: {sum(len(v) for v in batch_results.values())} verdicts")
            time.sleep(SECONDS_BETWEEN_CALLS)

    total_agree, total_pairs = 0, 0
    unanimous, non_unanimous_examples = 0, []
    for key, verdicts in rule_verdicts.items():
        if len(verdicts) < 2:
            continue  # a repeat failed/dropped a trial; can't compare
        agree, pairs = _pairwise_agreement(verdicts)
        total_agree += agree
        total_pairs += pairs
        if len(set(verdicts)) == 1:
            unanimous += 1
        else:
            non_unanimous_examples.append((key, verdicts))

    n_rules = sum(1 for v in rule_verdicts.values() if len(v) >= 2)
    pairwise_pct = 100 * total_agree / total_pairs if total_pairs else float("nan")
    unanimous_pct = 100 * unanimous / n_rules if n_rules else float("nan")

    print(f"\n{label}: {n_rules} rules compared, {total_pairs} verdict pairs")
    print(f"  pairwise agreement: {pairwise_pct:.1f}%")
    print(f"  unanimous (3/3) agreement: {unanimous_pct:.1f}%")
    if non_unanimous_examples:
        print(f"  {len(non_unanimous_examples)} rules had disagreement, e.g.:")
        for (case_id, nct_id, rule_type, rule_text), verdicts in non_unanimous_examples[:5]:
            print(f"    [{case_id}] {nct_id} ({rule_type}) {rule_text[:70]!r}: {verdicts}")

    return {
        "label": label,
        "temperature": temperature,
        "n_rules": n_rules,
        "total_pairs": total_pairs,
        "pairwise_agreement_pct": pairwise_pct,
        "unanimous_agreement_pct": unanimous_pct,
        "disagreements": non_unanimous_examples,
    }


def run_step5d(cases, trials_by_id):
    """
    Step 5d: measures the actual production double-call merge
    (eligibility_checker._merge_double_check), not just raw single calls.
    Each "repeat" here is itself two raw calls merged into one final
    verdict set -- so this measures (a) how often 3 *independent* merged
    results agree with each other, and (b) how much the merge itself
    shifts rules to UNKNOWN (comparing the pooled raw-call answers before
    merging against the pooled merged answers after).
    """
    label = "Step 5d (double-call merge, model default temperature)"
    print(f"\n{'=' * 70}\nCondition: {label}\n{'=' * 70}")

    rule_verdicts = {}  # (case, nct_id, type, text) -> [merged answer per repeat]
    unknown_before, total_before = 0, 0
    unknown_after, total_after = 0, 0

    for case in cases:
        case_id = case["id"]
        patient = Patient(**case["patient"])
        candidates = search_trials(
            patient.to_search_text(), n_results=TRIALS_PER_CASE,
            patient_age=patient.age, patient_sex=patient.sex,
        )
        trials = [trials_by_id[c["nct_id"]] for c in candidates if c["nct_id"] in trials_by_id]
        print(f"\n{case_id}: {len(trials)} trials")

        for repeat in range(REPEATS):
            try:
                result_a = _call_batch_raw(trials, patient, return_raw=True)
                result_b = _call_batch_raw(trials, patient, return_raw=True)
            except Exception as e:
                print(f"  repeat {repeat + 1}/{REPEATS}: FAILED ({type(e).__name__}), skipping this repeat")
                time.sleep(SECONDS_BETWEEN_CALLS)
                continue

            for tv in result_a.trial_verdicts + result_b.trial_verdicts:
                for v in tv.verdicts:
                    total_before += 1
                    if v.answer == "UNKNOWN":
                        unknown_before += 1

            merged = _merge_double_check(result_a, result_b)
            for tv in merged.trial_verdicts:
                for v in tv.verdicts:
                    total_after += 1
                    if v.answer == "UNKNOWN":
                        unknown_after += 1
                    key = (case_id, tv.nct_id, v.rule_type, v.rule_text)
                    rule_verdicts.setdefault(key, []).append(v.answer)

            print(f"  repeat {repeat + 1}/{REPEATS}: {sum(len(tv.verdicts) for tv in merged.trial_verdicts)} merged verdicts")
            time.sleep(SECONDS_BETWEEN_CALLS)

    total_agree, total_pairs = 0, 0
    unanimous, non_unanimous_examples = 0, []
    for key, verdicts in rule_verdicts.items():
        if len(verdicts) < 2:
            continue
        agree, pairs = _pairwise_agreement(verdicts)
        total_agree += agree
        total_pairs += pairs
        if len(set(verdicts)) == 1:
            unanimous += 1
        else:
            non_unanimous_examples.append((key, verdicts))

    n_rules = sum(1 for v in rule_verdicts.values() if len(v) >= 2)
    pairwise_pct = 100 * total_agree / total_pairs if total_pairs else float("nan")
    unanimous_pct = 100 * unanimous / n_rules if n_rules else float("nan")
    unknown_before_pct = 100 * unknown_before / total_before if total_before else float("nan")
    unknown_after_pct = 100 * unknown_after / total_after if total_after else float("nan")

    print(f"\n{label}: {n_rules} rules compared, {total_pairs} verdict pairs")
    print(f"  final-verdict pairwise agreement (3 merged repeats): {pairwise_pct:.1f}%")
    print(f"  final-verdict unanimous (3/3) agreement: {unanimous_pct:.1f}%")
    print(f"  UNKNOWN rate before merge (pooled raw calls): {unknown_before_pct:.1f}% ({unknown_before}/{total_before})")
    print(f"  UNKNOWN rate after merge: {unknown_after_pct:.1f}% ({unknown_after}/{total_after})")
    if non_unanimous_examples:
        print(f"  {len(non_unanimous_examples)} rules had disagreement among the 3 merged repeats, e.g.:")
        for (case_id, nct_id, rule_type, rule_text), verdicts in non_unanimous_examples[:5]:
            print(f"    [{case_id}] {nct_id} ({rule_type}) {rule_text[:70]!r}: {verdicts}")

    return {
        "label": label,
        "n_rules": n_rules,
        "pairwise_agreement_pct": pairwise_pct,
        "unanimous_agreement_pct": unanimous_pct,
        "unknown_before_pct": unknown_before_pct,
        "unknown_after_pct": unknown_after_pct,
        "disagreements": non_unanimous_examples,
    }


def main():
    with open(CASES_PATH) as f:
        all_cases = {c["id"]: c for c in json.load(f)["cases"]}
    with open(DATA_PATH) as f:
        trials_by_id = {t["nct_id"]: t for t in json.load(f)}

    cases = [all_cases[cid] for cid in SAMPLE_CASE_IDS]

    result = run_step5d(cases, trials_by_id)

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(f"{result['label']}: final pairwise={result['pairwise_agreement_pct']:.1f}%  "
          f"final unanimous={result['unanimous_agreement_pct']:.1f}%  (n_rules={result['n_rules']})")
    print(f"  UNKNOWN before merge: {result['unknown_before_pct']:.1f}%  "
          f"UNKNOWN after merge: {result['unknown_after_pct']:.1f}%")


if __name__ == "__main__":
    main()
