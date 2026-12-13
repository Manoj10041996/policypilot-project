"""Eligible document evidence for one question and date.

Only versions with an eligible lifecycle decision for ``as_of`` reach the context, and only the
canonical text of versions the source holds, so the source also bounds which documents can ever
be answered from.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final

from app.lifecycle.eligibility import EligibilityDecision, evaluate
from app.lifecycle.facts import BASELINE, Checkpoint, LifecycleFact
from app.retrieval.canonical import CanonicalSource, resolve_chunk
from app.retrieval.eligible import (
    AnswerContext,
    OverfetchLimits,
    build_answer_context,
    filter_candidates,
    retrieve_eligible,
)
from app.retrieval.models import CandidateChunk, CandidateSource, RetrievalResult
from app.retrieval.vector import ChunkVectorStore, retrieve_vector_candidates

TOP_K: Final = 6
LINKED_K: Final = 3  # extra places for graph-linked evidence, beyond the vector results
LIMITS: Final = OverfetchLimits(max_fetch=50)


@dataclass(frozen=True)
class DocumentEvidence:
    context: AnswerContext
    source: CanonicalSource
    scope: str = "the indexed documents"  # what could have been searched
    # What precedence may be judged with: the same decisions that chose the evidence, and the
    # catalog's recorded supersessions as (superseding key, superseded key).
    decisions: Mapping[str, EligibilityDecision] = field(default_factory=dict)
    checkpoint: Checkpoint = BASELINE
    supersedes: frozenset[tuple[str, str]] = frozenset()
    authority: Mapping[str, str] = field(default_factory=dict)  # version key -> authority tier


async def retrieve_documents(
    store: ChunkVectorStore,
    source: CanonicalSource,
    facts: Iterable[LifecycleFact],
    question: str,
    as_of: date,
    *,
    query_embedding: list[float] | None = None,
    checkpoint: Checkpoint = BASELINE,
    linked: Iterable[Mapping[str, Any]] = (),
) -> DocumentEvidence:
    """``linked``: records the graph pointed to. They are checked like vector results (canonical
    text, eligibility on the date) and get up to ``LINKED_K`` places of their own, because
    evidence reached by a link is often not the most similar text."""
    decisions = evaluate(facts, checkpoint, as_of)

    async def fetch(size: int) -> RetrievalResult:
        return await retrieve_vector_candidates(
            store, source, question, top_k=size, query_embedding=query_embedding
        )

    found = await retrieve_eligible(
        fetch, decisions, as_of, checkpoint=checkpoint, k=TOP_K, limits=LIMITS
    )
    held = {c.chunk_id for c in found.eligible}
    resolved = [
        resolve_chunk(
            source,
            chunk_id=record.get("id"),
            version_key_value=record.get("full_doc_id"),
            text=record.get("content"),
            score=float(record.get("distance") or 0.0),
            origin=CandidateSource.GRAPH,
        )
        for record in linked
    ]
    extra = filter_candidates(
        [c for c in resolved if isinstance(c, CandidateChunk) and c.chunk_id not in held],
        decisions,
        as_of,
        checkpoint=checkpoint,
    ).eligible[:LINKED_K]
    context = build_answer_context(
        (*found.eligible, *extra), decisions, as_of, checkpoint=checkpoint
    )
    return DocumentEvidence(context, source, decisions=decisions, checkpoint=checkpoint)
