"""Retrieval result types: candidate chunks that point into canonical document text (Task 21).

A ``CandidateChunk`` says "this span of this document version may be relevant". It is a pointer,
not an answer: its text is always a verbatim slice of the version's canonical text, never a stored
summary or a merged graph description. Whether a candidate may be shown to the answer model is a
separate, later decision (as-of eligibility, ``quotable``), so every candidate keeps the identity
needed to make it.
"""

from enum import StrEnum
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

from app.ingestion.models import SourceLocator

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class CandidateSource(StrEnum):
    VECTOR = "vector"
    GRAPH = "graph"


class DropReason(StrEnum):
    """Why a stored record did not become a candidate. Reported, never silently skipped."""

    MALFORMED_RECORD = "malformed_record"  # no chunk id or no text
    BAD_VERSION_KEY = "bad_version_key"  # the record's document id is not a ``DOC@vN`` key
    UNKNOWN_VERSION = "unknown_version"  # the catalog has no canonical text for that version
    TEXT_NOT_CANONICAL = "text_not_canonical"  # the stored text is not in the canonical text
    CHUNK_NOT_FOUND = "chunk_not_found"  # the graph tracks a chunk the chunk store no longer has


class ChunkSpan(BaseModel):
    """One place a chunk's text occurs in canonical text, and where that is in the source."""

    model_config = _FROZEN

    start: Annotated[int, Field(ge=0)]
    end: int
    locator: SourceLocator  # of the first block the span touches


MAX_OCCURRENCE_SPANS: Final = 20


class CandidateChunk(BaseModel):
    """One candidate span of one document version.

    ``text`` is always a verbatim slice of the version's canonical text, so a quote taken from it
    is valid for citation whatever else is true. *Where* it sits is verified only when the text
    occurs exactly once: then ``start``, ``end`` and ``locator`` are set. When it occurs more than
    once the position is ambiguous, those three stay ``None`` and every occurrence (up to
    ``MAX_OCCURRENCE_SPANS``) is listed in ``occurrence_spans``; the chunk store does not record
    which one was indexed, so none is assumed.
    """

    model_config = _FROZEN

    chunk_id: Annotated[str, Field(min_length=1)]
    version_key: Annotated[str, Field(min_length=1)]
    doc_id: Annotated[str, Field(min_length=1)]
    version: Annotated[int, Field(ge=1)]
    text: Annotated[str, Field(min_length=1)]  # verbatim canonical text
    start: Annotated[int, Field(ge=0)] | None = None
    end: int | None = None
    locator: SourceLocator | None = None
    score: Annotated[float, Field(allow_inf_nan=False)]
    source: CandidateSource
    via: tuple[str, ...] = ()  # graph path (entity names) that found it; never descriptions
    quotable: bool  # False if any occurrence touches ``recognized_only`` OCR: locate-only
    occurrences: Annotated[int, Field(ge=1)] = 1  # times the text occurs in the version
    occurrence_spans: tuple[ChunkSpan, ...] = ()  # every occurrence, only when ``occurrences`` > 1

    @property
    def position_verified(self) -> bool:
        return self.start is not None


class DroppedCandidate(BaseModel):
    model_config = _FROZEN

    chunk_id: str | None
    version_key: str | None
    reason: DropReason


class RetrievalResult(BaseModel):
    """Candidates in score order (ties by chunk id) and every record that was dropped."""

    model_config = _FROZEN

    candidates: tuple[CandidateChunk, ...]
    dropped: tuple[DroppedCandidate, ...] = ()
    raw_records: Annotated[int, Field(ge=0)] = 0  # records the store returned, before any drop


class GraphRetrievalResult(RetrievalResult):
    """Graph candidates plus what the bounded traversal did, so limits are never silent."""

    expanded_entities: tuple[str, ...] = ()  # entities whose provenance was read, in visit order
    fanout_truncated: bool = False  # some entity had more neighbours than ``max_fanout``
    visited_limit_reached: bool = False  # some entity was not visited because of ``max_visited``
    chunk_limit_reached: bool = False  # more candidate chunks existed than ``max_chunks``
    truncated_provenance: int = 0  # entities/relations whose chunk list is only the graph's own
