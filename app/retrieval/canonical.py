"""Turn a stored chunk record into a candidate that points into canonical text (Task 21).

The vector store holds copies of chunk text. Evidence is never taken from those copies: the span
is located in the version's canonical text from the catalog, and the candidate carries that text.
A copy that is not found there is dropped and reported, so a stale or altered index entry cannot
reach an answer.
"""

import re
from typing import Protocol

from pydantic import ValidationError

from app.ingestion.models import QUOTABLE, ParsedDocument
from app.retrieval.models import (
    MAX_OCCURRENCE_SPANS,
    CandidateChunk,
    CandidateSource,
    ChunkSpan,
    DroppedCandidate,
    DropReason,
)
from app.storage.catalog_models import DOC_ID, version_key

_VERSION_KEY = re.compile(r"^(?P<doc>.+)@v(?P<version>[1-9][0-9]*)$")


class CanonicalSource(Protocol):
    """Where canonical documents come from (the version catalog); ``LookupError`` if unknown."""

    def document(self, key: str) -> ParsedDocument: ...


def parse_version_key(value: object) -> tuple[str, int] | None:
    """``("POL-001", 2)`` for ``"POL-001@v2"``; ``None`` for anything that is not a version key."""
    if not isinstance(value, str):
        return None
    match = _VERSION_KEY.fullmatch(value)
    if match is None or not DOC_ID.fullmatch(match["doc"]) or len(match["doc"]) > 64:
        return None
    number = int(match["version"])
    return (match["doc"], number) if version_key(match["doc"], number) == value else None


def resolve_chunk(
    source: CanonicalSource,
    *,
    chunk_id: object,
    version_key_value: object,
    text: object,
    score: float,
    origin: CandidateSource,
    via: tuple[str, ...] = (),
) -> CandidateChunk | DroppedCandidate:
    """Resolve one stored record to a canonical candidate, or say why it cannot be."""
    identity = chunk_id if isinstance(chunk_id, str) and chunk_id else None
    key = version_key_value if isinstance(version_key_value, str) else None
    if identity is None or not isinstance(text, str) or not text:
        return DroppedCandidate(
            chunk_id=identity, version_key=key, reason=DropReason.MALFORMED_RECORD
        )
    parsed = parse_version_key(version_key_value)
    if parsed is None:
        return DroppedCandidate(
            chunk_id=identity, version_key=key, reason=DropReason.BAD_VERSION_KEY
        )
    doc_id, version = parsed
    assert key is not None
    try:
        document = source.document(key)
    except LookupError:
        return DroppedCandidate(
            chunk_id=identity, version_key=key, reason=DropReason.UNKNOWN_VERSION
        )
    spans = _occurrences(document.canonical_text, text)
    touched_per_span = [
        [b for b in document.blocks if b.char_start < end and b.char_end > start]
        for start, end in spans
    ]
    if not spans or not all(touched_per_span):  # absent, or part of it outside every block
        return DroppedCandidate(
            chunk_id=identity, version_key=key, reason=DropReason.TEXT_NOT_CANONICAL
        )
    every_block = [block for touched in touched_per_span for block in touched]
    unique = len(spans) == 1
    try:
        return CandidateChunk(
            chunk_id=identity,
            version_key=key,
            doc_id=doc_id,
            version=version,
            text=text,
            start=spans[0][0] if unique else None,
            end=spans[0][1] if unique else None,
            locator=touched_per_span[0][0].locator if unique else None,
            score=score,
            source=origin,
            via=via,
            quotable=all(b.citation_eligibility in QUOTABLE for b in every_block),
            occurrences=len(spans),
            occurrence_spans=()
            if unique
            else tuple(
                ChunkSpan(start=start, end=end, locator=touched[0].locator)
                for (start, end), touched in zip(spans, touched_per_span, strict=True)
            )[:MAX_OCCURRENCE_SPANS],
        )
    except ValidationError:  # a score that is not a number, or similar: never guess
        return DroppedCandidate(
            chunk_id=identity, version_key=key, reason=DropReason.MALFORMED_RECORD
        )


def _occurrences(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Every ``(start, end)`` where ``needle`` occurs, overlapping occurrences included."""
    spans: list[tuple[int, int]] = []
    position = haystack.find(needle)
    while position >= 0:
        spans.append((position, position + len(needle)))
        position = haystack.find(needle, position + 1)
    return spans
