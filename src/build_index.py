"""
Embeds each trial (title + summary + conditions) using a local
sentence-transformers model, and stores the embeddings + metadata
in a persistent ChromaDB collection on disk.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from age_utils import parse_age_to_years

# Sentinel bounds for trials with no stated minimum/maximum age, so Chroma's
# numeric $gte/$lte filters can treat "unbounded" uniformly instead of null.
NO_MIN_AGE = 0.0
NO_MAX_AGE = 150.0

DATA_PATH = Path(__file__).parent.parent / "data" / "trials.json"
CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "trials"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64


def trial_to_text(trial: dict) -> str:
    """Build the text we embed for a trial: what the patient-facing search should match against."""
    parts = [
        trial.get("title") or "",
        trial.get("summary") or "",
        "Conditions: " + ", ".join(trial.get("conditions") or []),
    ]
    return "\n".join(p for p in parts if p)


def trial_metadata(trial: dict) -> dict:
    """Chroma metadata values must be str/int/float/bool (no lists/None), so we flatten here."""
    min_age_years = parse_age_to_years(trial.get("minimum_age"))
    max_age_years = parse_age_to_years(trial.get("maximum_age"))
    return {
        "title": trial.get("title") or "",
        "conditions": ", ".join(trial.get("conditions") or []),
        "minimum_age": trial.get("minimum_age") or "",
        "maximum_age": trial.get("maximum_age") or "",
        # Numeric, sentinel-bounded copies so Chroma's where filter can do
        # age-range comparisons directly (see search_trials.py).
        "minimum_age_years": min_age_years if min_age_years is not None else NO_MIN_AGE,
        "maximum_age_years": max_age_years if max_age_years is not None else NO_MAX_AGE,
        "sex": (trial.get("sex") or "ALL").upper(),
        "healthy_volunteers": bool(trial.get("healthy_volunteers")),
        "overall_status": trial.get("overall_status") or "",
    }


def main():
    print(f"Loading trials from {DATA_PATH}")
    with open(DATA_PATH) as f:
        trials = json.load(f)
    print(f"  -> {len(trials)} trials")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    # embedding_function=None: we provide our own precomputed embeddings below,
    # instead of letting Chroma manage the model.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
    )

    print(f"Embedding and indexing {len(trials)} trials in batches of {BATCH_SIZE}...")
    for start in range(0, len(trials), BATCH_SIZE):
        batch = trials[start : start + BATCH_SIZE]

        ids = [t["nct_id"] for t in batch]
        texts = [trial_to_text(t) for t in batch]
        metadatas = [trial_metadata(t) for t in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"  indexed {min(start + BATCH_SIZE, len(trials))}/{len(trials)}")

    print(f"\nDone. Collection '{COLLECTION_NAME}' now has {collection.count()} trials.")
    print(f"Stored at: {CHROMA_PATH}")


if __name__ == "__main__":
    main()
