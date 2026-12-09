"""Metadata candidates read from a parsed document (Task 10): ID, version, status, dates, owner.

Extraction only finds values; it never decides which value is right. Each candidate keeps
separately:

- ``raw_value``: the text exactly as written in the document;
- ``normalized_value``: a comparison form (``normalize``), or ``None`` when the text has none;
- its source and location (block locator, or running header/footer field, pages and part);
- the citation eligibility of the text it was read from, so OCR text stays an unverified
  candidate (decision D57).

Where candidates are looked for, all deterministic:

1. Labelled table rows: two-cell, non-header rows whose first cell is a known label, in tables
   that start in the front matter (first ``FRONT_BLOCKS`` blocks) or back matter (last
   ``BACK_BLOCKS`` blocks). A table that starts there is read to its end.
2. Labelled lines ``Label: value`` in paragraphs and headings of the front or back matter, one
   candidate per line (wiki pages put several on one block, separated by line breaks) or per
   `` | ``-separated segment of a line (letter templates).
3. Running headers and footers (``page_header``, ``page_footer`` and their first/even-page
   variants) in the corpus' exact format ``… · <ID> · Version <n>`` and
   ``<ID> v<n> · … · Owner: <name>``. OCR documents use the tolerant OCR reader
   (``app.ingestion.ocr.furniture``), which locates values without correcting them.

Body text is not searched: glossaries, findings and related-document tables reuse the same label
words for other things. Labels come from a fixed list (``LABELS``); a label that names two fields
("Effective / Issued Date") gives a candidate for each, because the document itself states the
date is both. "Issue Date" alone is never an effective date, and an explicit "Status at Issue" is
kept apart from a generic "Status".
"""

import re
from collections.abc import Iterator
from datetime import date, datetime
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.ingestion.models import (
    BlockKind,
    CitationEligibility,
    HeaderField,
    ParsedDocument,
    SourceLocator,
    TextBlock,
)
from app.ingestion.ocr.furniture import furniture_fields

FRONT_BLOCKS: Final = 20  # front matter: blocks 0..19
BACK_BLOCKS: Final = 10  # back matter: the last 10 blocks


class MetadataField(StrEnum):
    DOC_ID = "doc_id"
    TITLE = "title"
    VERSION = "version"
    STATUS = "status"  # a generic printed status; its meaning (at issue or now) is not assumed
    STATUS_AT_ISSUE = "status_at_issue"  # explicitly the status when the document was issued
    EFFECTIVE_DATE = "effective_date"
    ISSUED_DATE = "issued_date"
    OWNER = "owner"


# Registry columns compared with the document field of the same name, in registry column order.
REGISTRY_FIELDS: Final = (
    MetadataField.DOC_ID,
    MetadataField.TITLE,
    MetadataField.VERSION,
    MetadataField.STATUS,
    MetadataField.EFFECTIVE_DATE,
    MetadataField.OWNER,
)

# Label (case-folded, single spaces, " / " around slashes) -> fields it names.
LABELS: Final[dict[str, tuple[MetadataField, ...]]] = {
    "document id": (MetadataField.DOC_ID,),
    "report number": (MetadataField.DOC_ID,),
    "memo id": (MetadataField.DOC_ID,),
    "template id": (MetadataField.DOC_ID,),
    "title": (MetadataField.TITLE,),
    "version": (MetadataField.VERSION,),
    "status": (MetadataField.STATUS,),
    "status at issue": (MetadataField.STATUS_AT_ISSUE,),
    "effective date": (MetadataField.EFFECTIVE_DATE,),
    "effective": (MetadataField.EFFECTIVE_DATE,),
    "edition / effective date": (MetadataField.EFFECTIVE_DATE,),
    "effective / issued date": (MetadataField.EFFECTIVE_DATE, MetadataField.ISSUED_DATE),
    "effective / issued": (MetadataField.EFFECTIVE_DATE, MetadataField.ISSUED_DATE),
    "issue date": (MetadataField.ISSUED_DATE,),
    "issued date": (MetadataField.ISSUED_DATE,),
    "issued": (MetadataField.ISSUED_DATE,),
    "owner": (MetadataField.OWNER,),
    "policy owner": (MetadataField.OWNER,),
    "report owner": (MetadataField.OWNER,),
    "review owner": (MetadataField.OWNER,),
    "document owner": (MetadataField.OWNER,),
}

SEGMENT_SEPARATOR: Final = " | "  # "Template ID: LTR-06 | Version 1 | Effective Date: …"
LABELLED_LINE: Final = re.compile(r"^\s*(?P<label>[^:\n]{1,40}?)\s*:\s*(?P<value>.*?)\s*$")
HEADER_LINE: Final = re.compile(r"· (?P<doc_id>\S+) · Version (?P<version>\S+)$")
FOOTER_LINE: Final = re.compile(r"^(?P<doc_id>\S+) v(?P<version>\S+) · .+ · Owner: (?P<owner>.+)$")
FURNITURE_NAMES: Final = re.compile(r"^(?:first_|even_)?page_(?P<kind>header|footer)$")
ARCHIVE_WORD: Final = re.compile(r"\barchive\b", re.IGNORECASE)
WHOLE_VERSION: Final = re.compile(r"^(?:version\s*|v)?0*(?P<number>\d+)(?:\.0+)?$")
ID_WITH_VERSION: Final = re.compile(r"^(?P<doc_id>\S+)(?:\s+v\d+)?$")
ISO_DATE: Final = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LONG_DATE_FORMAT: Final = "%B %d, %Y"  # "January 1, 2025"


class CandidateSource(StrEnum):
    LABELLED_TABLE_ROW = "labelled_table_row"
    LABELLED_LINE = "labelled_line"
    RUNNING_HEADER = "running_header"
    RUNNING_FOOTER = "running_footer"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MetadataCandidate(_Frozen):
    field: MetadataField
    raw_value: str  # exactly as written
    normalized_value: str | None  # comparison form; None when the text has no comparable form
    source: CandidateSource
    label: str  # the label as written, or the header field name for running headers/footers
    locator: SourceLocator | None = None  # for block candidates
    header_name: str | None = None  # for running header/footer candidates
    header_pages: tuple[int, ...] = ()  # PDF pages that print this header/footer text
    header_part: str | None = None  # DOCX part that holds this header/footer
    citation_eligibility: CitationEligibility


class DocumentMetadata(_Frozen):
    candidates: tuple[MetadataCandidate, ...]
    # Header/footer lines that mark the copy as archived, as written. A signal, not evidence.
    printed_archive_markings: tuple[str, ...] = ()

    def for_field(self, field: MetadataField) -> tuple[MetadataCandidate, ...]:
        return tuple(c for c in self.candidates if c.field is field)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def normalize_label(label: str) -> str:
    return re.sub(r"\s*/\s*", " / ", _collapse(label).casefold())


def _date(raw: str) -> str | None:
    text = raw.strip()
    try:
        if ISO_DATE.fullmatch(text):
            return date.fromisoformat(text).isoformat()
        return datetime.strptime(text, LONG_DATE_FORMAT).date().isoformat()
    except ValueError:
        return None


def normalize(field: MetadataField, raw: str) -> str | None:
    """The comparison form of ``raw`` for ``field``, or ``None`` when it has none.

    Used only to compare; raw values are always kept. Rules: document IDs keep their case and
    drop a trailing " v<n>"; versions are whole numbers ("3.0", "v3", "Version 3" -> "3"); dates
    are ISO dates or "Month D, YYYY" (-> ISO); statuses and titles are case-folded with single
    spaces; an owner is the name before the first comma, case-folded.
    """
    text = _collapse(raw)
    if not text:
        return None
    match field:
        case MetadataField.DOC_ID:
            found = ID_WITH_VERSION.fullmatch(text)
            return found.group("doc_id") if found else None
        case MetadataField.VERSION:
            number = WHOLE_VERSION.fullmatch(text.casefold())
            return number.group("number") if number else None
        case MetadataField.EFFECTIVE_DATE | MetadataField.ISSUED_DATE:
            return _date(text)
        case MetadataField.OWNER:
            name = text.split(",", 1)[0].strip()
            return name.casefold() or None
        case _:
            return text.casefold()


def _candidate(
    field: MetadataField,
    raw: str,
    source: CandidateSource,
    label: str,
    eligibility: CitationEligibility,
    *,
    locator: SourceLocator | None = None,
    header: HeaderField | None = None,
) -> MetadataCandidate:
    return MetadataCandidate(
        field=field,
        raw_value=raw,
        normalized_value=normalize(field, raw),
        source=source,
        label=label,
        locator=locator,
        header_name=header.name if header else None,
        header_pages=header.pages if header else (),
        header_part=header.part if header else None,
        citation_eligibility=eligibility,
    )


def _in_window(index: int, count: int) -> bool:
    return index < FRONT_BLOCKS or index >= count - BACK_BLOCKS


def _table_starts(blocks: tuple[TextBlock, ...]) -> dict[int, int]:
    starts: dict[int, int] = {}
    for block in blocks:
        table = block.locator.table_index
        if block.kind is BlockKind.TABLE_ROW and table is not None:
            starts.setdefault(table, block.locator.block_index)
    return starts


def _block_candidates(document: ParsedDocument) -> Iterator[MetadataCandidate]:
    count = len(document.blocks)
    starts = _table_starts(document.blocks)
    for block in document.blocks:
        index = block.locator.block_index
        if block.kind is BlockKind.TABLE_ROW:
            table = block.locator.table_index
            assert table is not None  # guaranteed by TextBlock validation
            if block.is_header_row or len(block.cells) != 2 or not _in_window(starts[table], count):
                continue
            label, value = block.cells[0].text, block.cells[1].text.strip()
            for field in LABELS.get(normalize_label(label), ()):
                if value:
                    yield _candidate(
                        field,
                        value,
                        CandidateSource.LABELLED_TABLE_ROW,
                        label.strip(),
                        block.citation_eligibility,
                        locator=block.locator,
                    )
        elif block.kind in (BlockKind.PARAGRAPH, BlockKind.HEADING) and _in_window(index, count):
            segments = (s for line in block.text.split("\n") for s in line.split(SEGMENT_SEPARATOR))
            for segment in segments:
                found = LABELLED_LINE.match(segment)
                if found is None or not found.group("value"):
                    continue
                for field in LABELS.get(normalize_label(found.group("label")), ()):
                    yield _candidate(
                        field,
                        found.group("value"),
                        CandidateSource.LABELLED_LINE,
                        found.group("label"),
                        block.citation_eligibility,
                        locator=block.locator,
                    )


def _furniture_values(line: str, ocr: bool) -> list[tuple[MetadataField, str]]:
    if ocr:
        found = furniture_fields(line)
        keys = (
            ("document_id", MetadataField.DOC_ID),
            ("version", MetadataField.VERSION),
            ("owner", MetadataField.OWNER),
        )
        return [(field, found[key]) for key, field in keys if key in found]
    if footer := FOOTER_LINE.match(line):
        return [
            (MetadataField.DOC_ID, footer.group("doc_id")),
            (MetadataField.VERSION, footer.group("version")),
            (MetadataField.OWNER, footer.group("owner")),
        ]
    if header := HEADER_LINE.search(line):
        return [
            (MetadataField.DOC_ID, header.group("doc_id")),
            (MetadataField.VERSION, header.group("version")),
        ]
    return []


def _furniture_candidates(
    document: ParsedDocument,
) -> tuple[list[MetadataCandidate], list[str]]:
    ocr = document.ocr is not None
    # Running headers/footers of a scan are OCR text and never source-verified.
    eligibility = CitationEligibility.RECOGNIZED_ONLY if ocr else CitationEligibility.SOURCE_TEXT
    candidates: list[MetadataCandidate] = []
    markings: list[str] = []
    for header in document.headers:
        kind = FURNITURE_NAMES.fullmatch(header.name)
        if kind is None:
            continue
        source = (
            CandidateSource.RUNNING_HEADER
            if kind.group("kind") == "header"
            else CandidateSource.RUNNING_FOOTER
        )
        for raw_line in header.value.split("\n"):
            line = raw_line.strip()
            if ARCHIVE_WORD.search(line):
                markings.append(line)
            for field, value in _furniture_values(line, ocr):
                candidates.append(
                    _candidate(field, value, source, header.name, eligibility, header=header)
                )
    return candidates, markings


def extract_metadata(document: ParsedDocument) -> DocumentMetadata:
    """Every metadata candidate in the document's front/back matter and running furniture."""
    furniture, markings = _furniture_candidates(document)
    return DocumentMetadata(
        candidates=(*_block_candidates(document), *furniture),
        printed_archive_markings=tuple(markings),
    )
