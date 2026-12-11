"""Vector candidate retrieval over the LightRAG chunk store (Task 21, slice 1).

Asks the chunk vector store for the nearest records, then rebuilds every candidate from canonical
text with its version identity and locator. Nothing here decides whether a version may be used on
a date (that is as-of enforcement) and nothing here reads entity or relationship descriptions.
"""

from typing import Any, Protocol

from app.retrieval.canonical import CanonicalSource, resolve_chunk
from app.retrieval.models import (
    CandidateChunk,
    CandidateSource,
    DroppedCandidate,
    RetrievalResult,
)


class ChunkVectorStore(Protocol):
    """The part of LightRAG's chunk vector storage used here (``rag.chunks_vdb``)."""

    async def query(
        self, query: str, top_k: int, query_embedding: list[float] | None = None
    ) -> list[dict[str, Any]]: ...


def require_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return top_k


async def retrieve_vector_candidates(
    store: ChunkVectorStore,
    source: CanonicalSource,
    question: str,
    *,
    top_k: int,
    query_embedding: list[float] | None = None,
) -> RetrievalResult:
    """Candidate chunks nearest to ``question``, best first (ties by chunk id), deduplicated.

    Pass ``query_embedding`` when the same question is searched more than once (adaptive
    over-fetching): the store then does not embed it again on every round."""
    limit = require_top_k(top_k)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be non-blank text")
    records = await store.query(question, limit, query_embedding)
    best: dict[str, CandidateChunk] = {}
    dropped: list[DroppedCandidate] = []
    for record in records:
        resolved = resolve_chunk(
            source,
            chunk_id=record.get("id"),
            version_key_value=record.get("full_doc_id"),
            text=record.get("content"),
            score=_score(record.get("distance")),
            origin=CandidateSource.VECTOR,
        )
        if isinstance(resolved, DroppedCandidate):
            dropped.append(resolved)
        elif resolved.chunk_id not in best or resolved.score > best[resolved.chunk_id].score:
            best[resolved.chunk_id] = resolved
    ordered = sorted(best.values(), key=lambda c: (-c.score, c.chunk_id))
    return RetrievalResult(
        candidates=tuple(ordered), dropped=tuple(dropped), raw_records=len(records)
    )


def _score(value: object) -> float:
    return (
        float(value)
        if isinstance(value, int | float) and not isinstance(value, bool)
        else float("nan")
    )
