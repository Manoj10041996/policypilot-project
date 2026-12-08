"""Pieces shared by the format parsers: explicit errors and assembly of constructed text."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import (
    BlockKind,
    CitationEligibility,
    OcrEvidence,
    SourceLocator,
    TableCell,
    TextBlock,
)

BLOCK_SEPARATOR = "\n"  # between blocks when a parser builds canonical_text from extracted blocks
CELL_SEPARATOR = " | "  # between cell texts in the text of a table row


class DocumentParseError(Exception):
    """A file could not be parsed. ``reason`` explains why; it never contains document text."""

    def __init__(self, source_format: SourceFormat, reason: str) -> None:
        super().__init__(f"{source_format.value}: {reason}")
        self.source_format = source_format
        self.reason = reason


def load_error(source_format: SourceFormat, error: Exception) -> DocumentParseError:
    """A library could not open structurally valid input; name only the error type, not content."""
    return DocumentParseError(source_format, f"could not be opened ({type(error).__name__})")


class ParserNotAvailableError(DocumentParseError):
    """No parser exists for this format yet."""

    def __init__(self, source_format: SourceFormat) -> None:
        super().__init__(source_format, "no parser for this format yet")


@dataclass(frozen=True, slots=True)
class PendingBlock:
    """A block before its offsets and block index are known."""

    kind: BlockKind
    text: str
    section_path: tuple[str, ...] = ()
    heading_level: int | None = None
    cells: tuple[TableCell, ...] = ()
    is_header_row: bool = False
    table_index: int | None = None
    row_index: int | None = None
    list_depth: int | None = None
    list_ordinal: int | None = None
    sheet: str | None = None
    cell_range: str | None = None
    slide: int | None = None
    page: int | None = None
    page_end: int | None = None
    citation_eligibility: CitationEligibility = CitationEligibility.SOURCE_TEXT
    ocr: OcrEvidence | None = None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assemble(pending: Sequence[PendingBlock]) -> tuple[str, tuple[TextBlock, ...]]:
    """Join block texts with ``BLOCK_SEPARATOR`` and record each block's exact offsets."""
    pieces: list[str] = []
    blocks: list[TextBlock] = []
    position = 0
    for index, item in enumerate(pending):
        if index:
            pieces.append(BLOCK_SEPARATOR)
            position += len(BLOCK_SEPARATOR)
        start = position
        pieces.append(item.text)
        position += len(item.text)
        blocks.append(
            TextBlock(
                kind=item.kind,
                text=item.text,
                char_start=start,
                char_end=position,
                locator=SourceLocator(
                    block_index=index,
                    section_path=item.section_path,
                    table_index=item.table_index,
                    row_index=item.row_index,
                    sheet=item.sheet,
                    cell_range=item.cell_range,
                    slide=item.slide,
                    page=item.page,
                    page_end=item.page_end,
                ),
                heading_level=item.heading_level,
                cells=item.cells,
                is_header_row=item.is_header_row,
                list_depth=item.list_depth,
                list_ordinal=item.list_ordinal,
                citation_eligibility=item.citation_eligibility,
                ocr=item.ocr,
            )
        )
    return "".join(pieces), tuple(blocks)
