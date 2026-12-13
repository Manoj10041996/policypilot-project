"""The passages a model may choose between: exact slices of eligible evidence (Phase 6).

The model never writes evidence. It picks span ids, and code copies the span's text, which is a
slice of the stored canonical text (documents) or of the integrity-checked regulation text.
Document spans are sentences, so one duty is not quoted along with its neighbour; regulation
spans are paragraphs, so a rule keeps its conditions.
"""

import re
from collections.abc import Iterator, Sequence
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.ingestion.models import QUOTABLE, BlockKind, ParsedDocument, TextBlock
from app.retrieval.canonical import CanonicalSource
from app.retrieval.eligible import AnswerContext, ContextChunk
from app.tools.regulations import RegulationEvidence

# What one prompt may offer. Six chunks of the CPS-SOP-211 sample hold at most 150 passages
# and about 9,200 characters.
MAX_SPANS: Final = 200
MAX_SPAN_CHARS: Final = 24_000  # passage text and table headers, all together
MIN_SPAN_CHARS: Final = 15
_SENTENCE_GAP: Final = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])")
_PARAGRAPH_GAP: Final = re.compile(r"\n\s*\n")
_LETTERED: Final = re.compile(r"\([A-Z]\) ")  # "(A) ...": a condition of the paragraph above
_INSTRUCTION: Final = re.compile(
    r"\b(?:ignore|disregard|forget)\b.{0,40}?\b(?:instructions|the above|system prompt)\b"
    r"|\byou are (?:now )?(?:an? |the )?(?:ai|assistant|language model)\b"
    r"|\bsystem prompt\b",
    re.IGNORECASE,
)


class SpanSource(StrEnum):
    DOCUMENT = "document"
    REGULATION = "regulation"


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    span_id: str
    source: SpanSource
    text: str
    start: int  # offsets of ``text`` in the canonical or regulation text
    end: int
    context: str = ""  # a table's header row: read for relevance, never quoted
    doc_id: str | None = None
    version: int | None = None
    version_key: str | None = None
    reg_ref: str | None = None
    provisional: bool = False  # from a version whose validity or identity is not confirmed


def looks_like_instruction(text: str) -> bool:
    """Evidence that tries to instruct the assistant is never offered to it."""
    return _INSTRUCTION.search(text) is not None


def _pieces(text: str, gap: re.Pattern[str]) -> Iterator[tuple[int, str]]:
    """``(offset, piece)`` for each non-blank piece of ``text`` between ``gap`` matches."""
    boundaries = [(match.start(), match.end()) for match in gap.finditer(text)]
    start = 0
    for end, following in [*boundaries, (len(text), len(text))]:
        raw = text[start:end]
        piece = raw.strip()
        if piece:
            yield start + len(raw) - len(raw.lstrip()), piece
        start = following


def _touched(document: ParsedDocument, chunk: ContextChunk) -> Iterator[TextBlock]:
    ranges = (
        [(chunk.start, chunk.end)]
        if chunk.start is not None and chunk.end is not None
        else [(span.start, span.end) for span in chunk.occurrence_spans]
    )
    for block in document.blocks:
        if any(block.char_start < end and block.char_end > start for start, end in ranges):
            yield block


def _table_header(document: ParsedDocument, block: TextBlock) -> str:
    table = block.locator.table_index
    if block.kind is not BlockKind.TABLE_ROW or table is None:
        return ""
    return next(
        (b.text for b in document.blocks if b.is_header_row and b.locator.table_index == table),
        "",
    )


def bound_spans(spans: Sequence[EvidenceSpan]) -> tuple[tuple[EvidenceSpan, ...], int]:
    """``(offered, omitted)``: in rank order, within the count and size limits.

    A passage too big for the space left is skipped, not cut: a quote is whole or absent.
    """
    offered: list[EvidenceSpan] = []
    size = 0
    for span in spans:
        length = len(span.text) + len(span.context)
        if len(offered) < MAX_SPANS and size + length <= MAX_SPAN_CHARS:
            offered.append(span)
            size += length
    return tuple(offered), len(spans) - len(offered)


def document_spans(context: AnswerContext, source: CanonicalSource) -> tuple[EvidenceSpan, ...]:
    """Sentences of the blocks behind the eligible chunks, in chunk rank order, once each."""
    spans: list[EvidenceSpan] = []
    seen: set[tuple[str, int]] = set()
    for chunk in context.chunks:
        document = source.document(chunk.version_key)
        for block in _touched(document, chunk):
            if (
                block.kind is BlockKind.HEADING
                or block.is_header_row
                or block.citation_eligibility not in QUOTABLE
            ):
                continue
            for offset, piece in _pieces(block.text, _SENTENCE_GAP):
                start = block.char_start + offset
                if (chunk.version_key, start) in seen or len(piece) < MIN_SPAN_CHARS:
                    continue
                seen.add((chunk.version_key, start))
                spans.append(
                    EvidenceSpan(
                        span_id=f"S{len(spans) + 1}",
                        source=SpanSource.DOCUMENT,
                        text=piece,
                        start=start,
                        end=start + len(piece),
                        context=_table_header(document, block),
                        doc_id=chunk.doc_id,
                        version=chunk.version,
                        version_key=chunk.version_key,
                        provisional=chunk.provisional,
                    )
                )
    return tuple(spans)


def regulation_spans(evidence: RegulationEvidence) -> tuple[EvidenceSpan, ...]:
    """The paragraphs of one regulation version (headings and source notes left out).

    A paragraph ending in a colon keeps the lettered conditions it introduces, so an exception is
    never cut off its rule.
    """
    ranges: list[tuple[int, int]] = []
    for offset, piece in _pieces(evidence.text, _PARAGRAPH_GAP):
        if piece.startswith(("#", ">")):
            continue
        if ranges and _LETTERED.match(piece):
            start, end = ranges[-1]
            opening = evidence.text[start:end].split("\n\n")[0].rstrip()
            if opening.endswith(":"):
                ranges[-1] = (start, offset + len(piece))
                continue
        ranges.append((offset, offset + len(piece)))
    return tuple(
        EvidenceSpan(
            span_id=f"S{number}",
            source=SpanSource.REGULATION,
            text=evidence.text[start:end],
            start=start,
            end=end,
            reg_ref=evidence.reg_ref,
        )
        for number, (start, end) in enumerate(ranges, start=1)
    )
