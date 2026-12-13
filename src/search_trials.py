"""
Semantic search over the trials stored in ChromaDB: given a free-text
patient description, retrieves a pool of the closest trials, then re-ranks
that pool with a cross-encoder for better precision at the top.

Retrieval (embeddings) is good at recall — finding plausible candidates out
of thousands of trials. A cross-encoder reads the patient text and a
candidate trial's text *together* in one pass (rather than comparing two
independently-computed vectors), which is slower per pair but much better
at judging "does this one actually fit" — so it's used only to re-order a
small pool, not to search the whole collection.
"""

from pathlib import Path

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "trials"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "ncbi/MedCPT-Cross-Encoder"

# Always retrieve at least this many candidates for the cross-encoder to
# re-rank, regardless of how many the caller ultimately wants — re-ranking
# a bigger pool gives the cross-encoder more chances to find a good match
# that embeddings ranked outside the caller's requested n_results.
RERANK_POOL_SIZE = 50

_model = None
_collection = None
_cross_encoder = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    return _cross_encoder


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


def _rerank_with_cross_encoder(query: str, candidates: list[dict]) -> list[dict]:
    """
    Re-scores each candidate's document text against the query with a
    cross-encoder and re-sorts best-first. Mutates and returns `candidates`.
    Unlike a raw embedding distance (lower is better), a cross-encoder
    score is higher-is-better — the "distance" field means the opposite
    thing here, but nothing downstream reads its absolute value, only the
    resulting sort order.
    """
    if not candidates:
        return candidates

    cross_encoder = _get_cross_encoder()
    pairs = [(query, c["document"]) for c in candidates]
    scores = cross_encoder.predict(pairs)

    for candidate, score in zip(candidates, scores):
        candidate["distance"] = float(score)

    candidates.sort(key=lambda c: c["distance"], reverse=True)
    return candidates


def search_trials(
    patient_description: str,
    n_results: int = 20,
    patient_age: int | None = None,
    patient_sex: str | None = None,
) -> list[dict]:
    """
    Retrieves a pool of candidate trials by embedding similarity, re-ranks
    that pool with a cross-encoder, and returns the top n_results, each as
    a dict with nct_id, document, metadata, and distance (the cross-encoder
    score — higher is better).

    If patient_age/patient_sex are given, trials whose stated eligibility
    rules them out are excluded before either model ranks anything — a hard
    filter applied at the database level rather than after the fact.
    """
    model = _get_model()
    collection = _get_collection()

    query_embedding = model.encode([patient_description]).tolist()
    where = _build_where_filter(patient_age, patient_sex)
    pool_size = max(RERANK_POOL_SIZE, n_results)

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=pool_size,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    candidates = [
        {
            "nct_id": results["ids"][0][i],
            "document": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        }
        for i in range(len(results["ids"][0]))
    ]

    reranked = _rerank_with_cross_encoder(patient_description, candidates)
    return reranked[:n_results]


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or (
        "55 year old woman with type 2 diabetes and high blood pressure, "
        "not pregnant, looking for a trial"
    )
    print(f"Query: {query}\n")

    for rank, match in enumerate(search_trials(query, n_results=5), start=1):
        print(f"{rank}. {match['nct_id']} — {match['metadata']['title']}")
        print(f"   cross-encoder score: {match['distance']:.4f}")
        print(f"   conditions: {match['metadata']['conditions']}")
        print()
