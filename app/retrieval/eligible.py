"""As-of enforcement before answer context, and bounded adaptive over-fetching (Task 21, slice 3).

Eligibility is decided elsewhere (``app.lifecycle.eligibility.evaluate`` over lifecycle facts);
this module only applies those decisions. The rules it enforces:

- A candidate passes only if its version has an *eligible* decision for the requested date.
  A version with no decision, or a decision for another date, never passes (fail closed).
- Text that may not be quoted (``recognized_only`` OCR) never passes into answer context.
- ``build_answer_context`` is the only way to build answer context and it filters itself, so there
  is no path from a candidate to the context that skips the check.

Over-fetching exists because the vector store ranks by similarity alone: superseded, retired or
future versions often look just like the operative one and can fill the whole top-k. The search
widens in bounded steps and stops at ``max_fetch``. It reports whether it found enough, ran out of
records, or hit its own limit. It never claims that nothing relevant was missed.
"""

from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import date
from enum import StrEnum
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

from app.ingestion.models import SourceLocator
from app.lifecycle.eligibility import EligibilityDecision, Reason
from app.lifecycle.facts import Checkpoint
from app.retrieval.models import (
    CandidateChunk,
    ChunkSpan,
    DroppedCandidate,
    RetrievalResult,
)

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)


class Gate(StrEnum):
    """Why a candidate was excluded when the lifecycle decision itself was not the reason."""

    NO_DECISION = "no_decision"  # the version is unknown at this checkpoint, or was not decided
    IDENTITY_MISMATCH = "identity_mismatch"  # the decision belongs to a different document
    NOT_QUOTABLE = "not_quotable"  # recognized_only OCR: may locate evidence, never be evidence


class ExcludedCandidate(BaseModel):
    model_config = _FROZEN

    chunk_id: str
    version_key: str
    reason: Reason | Gate


class FilterOutcome(BaseModel):
    model_config = _FROZEN

    eligible: tuple[CandidateChunk, ...]
    excluded: tuple[ExcludedCandidate, ...]


def validate_decisions(
    decisions: Mapping[str, EligibilityDecision], checkpoint: Checkpoint, as_of: date
) -> None:
    """Refuse decisions that were not made for this checkpoint and this date, or are misfiled.

    ``as_of`` (when the rules must apply) and the checkpoint (how much history is known) are
    independent inputs of the lifecycle engine; a decision made for either of the wrong values
    could let a version through that the question must not see.
    """
    for key, decision in decisions.items():
        if key != decision.version_key:
            raise ValueError(f"decision for {decision.version_key} is filed under version {key}")
        if decision.as_of != as_of:
            raise ValueError(f"decision for {key} was made for as_of {decision.as_of}, not {as_of}")
        if decision.state.checkpoint != checkpoint:
            raise ValueError(
                f"decision for {key} was made at checkpoint {decision.state.checkpoint.name}, "
                f"not {checkpoint.name}"
            )


def filter_candidates(
    candidates: Iterable[CandidateChunk],
    decisions: Mapping[str, EligibilityDecision],
    as_of: date,
    *,
    checkpoint: Checkpoint,
) -> FilterOutcome:
    """Keep the candidates whose version is eligible on ``as_of`` and whose text is quotable."""
    validate_decisions(decisions, checkpoint, as_of)
    eligible: list[CandidateChunk] = []
    excluded: list[ExcludedCandidate] = []
    for candidate in candidates:
        reason = _exclusion(candidate, decisions.get(candidate.version_key))
        if reason is None:
            eligible.append(candidate)
        else:
            excluded.append(
                ExcludedCandidate(
                    chunk_id=candidate.chunk_id, version_key=candidate.version_key, reason=reason
                )
            )
    return FilterOutcome(eligible=tuple(eligible), excluded=tuple(excluded))


def _exclusion(
    candidate: CandidateChunk, decision: EligibilityDecision | None
) -> Reason | Gate | None:
    if decision is None:
        return Gate.NO_DECISION
    if decision.doc_id != candidate.doc_id or decision.version_key != candidate.version_key:
        return Gate.IDENTITY_MISMATCH
    if not decision.eligible:
        return decision.reason
    if not candidate.quotable:
        return Gate.NOT_QUOTABLE
    return None


def merge_candidates(*groups: Iterable[CandidateChunk]) -> tuple[CandidateChunk, ...]:
    """Combine candidate lists: one entry per chunk (the best score), best first, ties by id.

    Vector scores are similarities and graph scores are distance-decayed ranking aids; they are
    not on one scale, so the merged order is a deterministic convenience, not a relevance order.
    """
    best: dict[str, CandidateChunk] = {}
    for group in groups:
        for candidate in group:
            current = best.get(candidate.chunk_id)
            if current is None or candidate.score > current.score:
                best[candidate.chunk_id] = candidate
    return tuple(sorted(best.values(), key=lambda c: (-c.score, c.chunk_id)))


# --- bounded adaptive over-fetching ---------------------------------------------------------


class Sufficiency(StrEnum):
    ENOUGH = "enough"  # k eligible chunks were found
    STORE_EXHAUSTED = "store_exhausted"  # the store returned everything it would; fewer than k
    SEARCH_LIMIT_REACHED = "search_limit_reached"  # stopped at ``max_fetch`` with fewer than k


class OverfetchLimits(BaseModel):
    """How far the search may widen. ``max_fetch`` cannot exceed the vector store's own limit."""

    model_config = _FROZEN

    max_fetch: Annotated[int, Field(ge=1, le=1000)] = 200
    growth: Annotated[int, Field(ge=2, le=10)] = 2


class EligibleRetrieval(BaseModel):
    """At most k eligible chunks, and an honest account of how the search ended."""

    model_config = _FROZEN

    eligible: tuple[CandidateChunk, ...]
    excluded: tuple[ExcludedCandidate, ...]  # from the final fetch
    dropped: tuple[DroppedCandidate, ...]  # records that could not be resolved, final fetch
    requested_k: int
    sufficiency: Sufficiency
    rounds: int
    fetch_sizes: tuple[int, ...]
    excluded_seen: int


Fetch = Callable[[int], Awaitable[RetrievalResult]]


async def retrieve_eligible(
    fetch: Fetch,
    decisions: Mapping[str, EligibilityDecision],
    as_of: date,
    *,
    checkpoint: Checkpoint,
    k: int,
    limits: OverfetchLimits,
) -> EligibleRetrieval:
    """Fetch ``k`` candidates, then widen (k, k*growth, ... up to ``max_fetch``) while too few
    are eligible. ``fetch(n)`` must return the ``n`` nearest records; embed the question once
    outside ``fetch`` and pass it on so that widening does not pay for the embedding again.

    The outcome says only what this bounded search found. ``STORE_EXHAUSTED`` means the store
    returned fewer records than were asked for (it may also apply its own similarity threshold);
    neither it nor ``ENOUGH`` is a claim that every relevant chunk was found."""
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= limits.max_fetch:
        raise ValueError(f"k must be an integer from 1 to max_fetch ({limits.max_fetch})")
    validate_decisions(decisions, checkpoint, as_of)
    sizes: list[int] = []
    size = k
    while True:
        sizes.append(size)
        result = await fetch(size)
        outcome = filter_candidates(result.candidates, decisions, as_of, checkpoint=checkpoint)
        if len(outcome.eligible) >= k:
            sufficiency = Sufficiency.ENOUGH
        elif result.raw_records < size:
            sufficiency = Sufficiency.STORE_EXHAUSTED
        elif size >= limits.max_fetch:
            sufficiency = Sufficiency.SEARCH_LIMIT_REACHED
        else:
            size = min(size * limits.growth, limits.max_fetch)
            continue
        return EligibleRetrieval(
            eligible=merge_candidates(outcome.eligible)[:k],
            excluded=outcome.excluded,
            dropped=result.dropped,
            requested_k=k,
            sufficiency=sufficiency,
            rounds=len(sizes),
            fetch_sizes=tuple(sizes),
            excluded_seen=len(outcome.excluded),
        )


# --- answer context -------------------------------------------------------------------------


class ContextChunk(BaseModel):
    """What the answer model may be shown: canonical text and where it came from. No scores,
    no graph paths, no descriptions."""

    model_config = _FROZEN

    chunk_id: str
    version_key: str
    doc_id: str
    version: int
    text: str
    start: int | None  # None when the text occurs more than once (position not verified)
    end: int | None
    locator: SourceLocator | None
    occurrences: int
    occurrence_spans: tuple[ChunkSpan, ...]
    provisional: bool = False  # the version's validity or identity is not confirmed


class AnswerContext(BaseModel):
    model_config = _FROZEN

    as_of: date
    chunks: tuple[ContextChunk, ...]


def build_answer_context(
    candidates: Iterable[CandidateChunk],
    decisions: Mapping[str, EligibilityDecision],
    as_of: date,
    *,
    checkpoint: Checkpoint,
) -> AnswerContext:
    """The only constructor of answer context: filters first, then keeps canonical chunk data."""
    outcome = filter_candidates(candidates, decisions, as_of, checkpoint=checkpoint)
    return AnswerContext(
        as_of=as_of,
        chunks=tuple(
            ContextChunk(
                chunk_id=c.chunk_id,
                version_key=c.version_key,
                doc_id=c.doc_id,
                version=c.version,
                text=c.text,
                start=c.start,
                end=c.end,
                locator=c.locator,
                occurrences=c.occurrences,
                occurrence_spans=c.occurrence_spans,
                provisional=decisions[c.version_key].provisional,
            )
            for c in outcome.eligible
        ),
    )
