"""Query and retrieval logic (adapted from sentrysearch)."""

from .embedder import embed_query
from .store import AudioStore


def search_audio(
    query: str,
    store: AudioStore,
    n_results: int = 5,
    verbose: bool = False,
) -> list[dict]:
    """Search indexed audio with a natural language query.

    Args:
        query: Natural language search string (Thai or English).
        store: AudioStore instance to search against.
        n_results: Maximum number of results to return.
        verbose: If True, print debug info to stderr.

    Returns:
        List of result dicts sorted by relevance (best first).
        Each dict contains: source_file, start_time, end_time,
        similarity_score, transcript.
    """
    query_embedding = embed_query(query, verbose=verbose)
    hits = store.search(query_embedding, n_results=n_results)

    results = []
    for hit in hits:
        results.append(
            {
                "source_file": hit["source_file"],
                "start_time": hit["start_time"],
                "end_time": hit["end_time"],
                "similarity_score": hit["score"],
                "transcript": hit.get("transcript", ""),
            }
        )

    return results
