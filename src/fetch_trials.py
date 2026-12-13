"""
Fetches currently recruiting clinical trials from the ClinicalTrials.gov API v2
for a fixed list of conditions, and saves the relevant fields to data/trials.json.
"""

import json
import time
from pathlib import Path

import requests

API_URL = "https://clinicaltrials.gov/api/v2/studies"

CONDITIONS = [
    "type 2 diabetes",
    "breast cancer",
    "asthma",
]

FIELDS = [
    "NCTId",
    "BriefTitle",
    "BriefSummary",
    "Condition",
    "EligibilityCriteria",
    "MinimumAge",
    "MaximumAge",
    "Sex",
    "HealthyVolunteers",
    "OverallStatus",
]

PAGE_SIZE = 100
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "trials.json"


def fetch_trials_for_condition(condition: str) -> list[dict]:
    """Fetch all RECRUITING studies for a single condition, paging through results."""
    trials = []
    page_token = None

    while True:
        params = {
            "query.cond": condition,
            "filter.overallStatus": "RECRUITING",
            "fields": ",".join(FIELDS),
            "pageSize": PAGE_SIZE,
        }
        if page_token:
            params["pageToken"] = page_token

        response = requests.get(API_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()

        for study in payload.get("studies", []):
            trials.append(parse_study(study, condition))

        page_token = payload.get("nextPageToken")
        if not page_token:
            break
        time.sleep(0.2)  # be polite to the API

    return trials


def parse_study(study: dict, searched_condition: str) -> dict:
    """Pull out just the fields we care about from the raw API response."""
    protocol = study.get("protocolSection", {})
    identification = protocol.get("identificationModule", {})
    description = protocol.get("descriptionModule", {})
    conditions_module = protocol.get("conditionsModule", {})
    eligibility = protocol.get("eligibilityModule", {})
    status = protocol.get("statusModule", {})

    return {
        "nct_id": identification.get("nctId"),
        "title": identification.get("briefTitle"),
        "summary": description.get("briefSummary"),
        "conditions": conditions_module.get("conditions", []),
        "searched_condition": searched_condition,
        "eligibility_criteria": eligibility.get("eligibilityCriteria"),
        "minimum_age": eligibility.get("minimumAge"),
        "maximum_age": eligibility.get("maximumAge"),
        "sex": eligibility.get("sex"),
        "healthy_volunteers": eligibility.get("healthyVolunteers"),
        "overall_status": status.get("overallStatus"),
    }


def main():
    all_trials = {}

    for condition in CONDITIONS:
        print(f"Fetching RECRUITING trials for: {condition}")
        trials = fetch_trials_for_condition(condition)
        print(f"  -> {len(trials)} trials found")

        for trial in trials:
            # dedupe across conditions by NCT ID (a trial can match more than one search)
            all_trials[trial["nct_id"]] = trial

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(list(all_trials.values()), f, indent=2)

    print(f"\nSaved {len(all_trials)} unique trials to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
