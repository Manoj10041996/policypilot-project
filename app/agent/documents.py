"""Eligible document evidence for one question and date.

Only versions with an eligible lifecycle decision for ``as_of`` reach the context, and only the
canonical text of versions the source holds, so the source also bounds which documents can ever
be answered from.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Final

from app.lifecycle.eligibility import EligibilityDecision, evaluate
from app.lifecycle.facts import BASELINE, Checkpoint, LifecycleFact
from app.retrieval.canonical import CanonicalSource
from app.retrieval.eligible import (
    AnswerContext,
    OverfetchLimits,
    build_answer_context,
    retrieve_eligible,
)
from app.retrieval.models import RetrievalResult
from app.retrieval.vector import ChunkVectorStore, retrieve_vector_candidates

TOP_K: Final = 6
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


async def retrieve_documents(
    store: ChunkVectorStore,
    source: CanonicalSource,
    facts: Iterable[LifecycleFact],
    question: str,
    as_of: date,
    *,
    query_embedding: list[float] | None = None,
    checkpoint: Checkpoint = BASELINE,
) -> DocumentEvidence:
    decisions = evaluate(facts, checkpoint, as_of)

    async def fetch(size: int) -> RetrievalResult:
        return await retrieve_vector_candidates(
            store, source, question, top_k=size, query_embedding=query_embedding
        )

    found = await retrieve_eligible(
        fetch, decisions, as_of, checkpoint=checkpoint, k=TOP_K, limits=LIMITS
    )
    context = build_answer_context(found.eligible, decisions, as_of, checkpoint=checkpoint)
    return DocumentEvidence(context, source, decisions=decisions, checkpoint=checkpoint)
