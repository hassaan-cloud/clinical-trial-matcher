"""
On-disk cache for eligibility verdicts, keyed by (patient, nct_id, model).
Re-running a search for the same patient (or re-checking a trial that
showed up for a different patient with the same profile) reuses cached
verdicts instead of re-spending an LLM call — important on a free-tier
rate limit where every call counts.
"""

import hashlib
import json
from pathlib import Path

CACHE_PATH = Path(__file__).parent.parent / "cache" / "eligibility_cache.json"

_cache: dict | None = None


def _load() -> dict:
    global _cache
    if _cache is None:
        if CACHE_PATH.exists():
            with open(CACHE_PATH) as f:
                _cache = json.load(f)
        else:
            _cache = {}
    return _cache


def _save() -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(_cache, f)


def _key(patient_json: str, nct_id: str, model: str) -> str:
    raw = f"{patient_json}|{nct_id}|{model}"
    return hashlib.sha256(raw.encode()).hexdigest()


def get(patient_json: str, nct_id: str, model: str) -> list[dict] | None:
    """Returns cached verdicts (as plain dicts, ready for RuleVerdict.model_validate)
    or None on a cache miss."""
    cache = _load()
    return cache.get(_key(patient_json, nct_id, model))


def set(patient_json: str, nct_id: str, model: str, verdicts: list[dict]) -> None:
    cache = _load()
    cache[_key(patient_json, nct_id, model)] = verdicts
    _save()
