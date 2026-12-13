"""
Semantic search over the trials stored in ChromaDB: given a free-text
patient description, returns the N closest matching trials.
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "trials"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_model = None
_collection = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
        )
    return _collection


def _build_where_filter(patient_age: int | None, patient_sex: str | None) -> dict | None:
    """
    Builds a Chroma metadata filter that excludes trials whose stated age
    range or sex restriction rules the patient out, so the vector search
    itself never has to consider (and potentially rank highly) a trial the
    patient can't actually enroll in.
    """
    clauses = []
    if patient_age is not None:
        clauses.append({"minimum_age_years": {"$lte": float(patient_age)}})
        clauses.append({"maximum_age_years": {"$gte": float(patient_age)}})
    if patient_sex is not None:
        clauses.append({"sex": {"$in": ["ALL", patient_sex.upper()]}})

    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def search_trials(
    patient_description: str,
    n_results: int = 20,
    patient_age: int | None = None,
    patient_sex: str | None = None,
) -> list[dict]:
    """
    Embed the patient description and return the n_results closest trials,
    each as a dict with nct_id, title, metadata, and similarity distance.

    If patient_age/patient_sex are given, trials whose stated eligibility
    rules them out are excluded before the vector search ranks anything —
    a hard filter applied at the database level rather than after the fact.
    """
    model = _get_model()
    collection = _get_collection()

    query_embedding = model.encode([patient_description]).tolist()
    where = _build_where_filter(patient_age, patient_sex)

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    for i in range(len(results["ids"][0])):
        matches.append(
            {
                "nct_id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )
    return matches


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or (
        "55 year old woman with type 2 diabetes and high blood pressure, "
        "not pregnant, looking for a trial"
    )
    print(f"Query: {query}\n")

    for rank, match in enumerate(search_trials(query, n_results=5), start=1):
        print(f"{rank}. {match['nct_id']} — {match['metadata']['title']}")
        print(f"   distance: {match['distance']:.4f}")
        print(f"   conditions: {match['metadata']['conditions']}")
        print()
