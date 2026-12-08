"""Parsed-document contract shared by every format parser (HTML, email, XLSX, PPTX, PDF and DOCX).

A parser turns the raw bytes of one file into a ``ParsedDocument``: one exact ``canonical_text``
plus an ordered list of ``TextBlock`` objects that point into it. Offsets are Python string indices
(Unicode code points) into ``canonical_text``, and the model refuses any block whose text is not
exactly ``canonical_text[char_start:char_end]``, so a citation located by offsets always quotes the
stored text verbatim.

``SourceLocator`` says where a block came from inside the file. It is deterministic (the same bytes
give the same locators) and deliberately holds no file path, document ID or version: those come
from the inventory and from metadata reconciliation. ``sheet`` and ``cell_range`` (XLSX) and
``slide`` (PPTX) are set by those parsers; ``page`` and ``page_end`` (PDF) give the page of a block
and, when it crosses a page break, its last page. Each XLSX ``TableCell`` also carries its own cell
coordinate in ``ref``. Page furniture (running headers and footers) is kept out of the body text and
stored as ``HeaderField`` entries that record where it was printed: PDF ``pages`` or DOCX ``part``.

Text recognised by OCR (the scanned PDFs) uses the same contract, with three independent facts kept
apart. Parse status is the parse outcome itself (a ``ParsedDocument`` or a ``DocumentParseError``).
Accuracy status (``OcrDocumentInfo.accuracy_status``) says whether recognition accuracy was measured
against reference transcriptions and whether it met the targets. Citation eligibility is per block:
``source_text`` for text read from the file's own text layer, ``source_verified`` for OCR text that
exactly matches a reviewed reference transcription, and ``recognized_only`` for all other OCR text,
which may differ from the printed page and must not be quoted as exact. OCR confidence is kept as
evidence (``OcrEvidence``) and never changes eligibility.

Nothing here is normalised for retrieval; that is a later, separate step.
"""

from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.ingestion.inventory import SourceFormat

NonNegative = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(ge=1)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Confidence = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]  # OCR word confidence
Points = Annotated[float, Field(allow_inf_nan=False)]  # PDF user-space units from the page top-left
_COORDINATE = r"[A-Z]{1,3}[1-9][0-9]*"
CellRef = Annotated[str, Field(pattern=rf"^{_COORDINATE}$")]  # one cell, e.g. "B4"
CellRange = Annotated[str, Field(pattern=rf"^{_COORDINATE}(:{_COORDINATE})?$")]  # "B4" or "A4:C4"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BlockKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE_ROW = "table_row"
    EMAIL_HEADERS = "email_headers"  # the header lines that open one message of an email thread
    # a paragraph of a slide's speaker notes, not shown on the slide itself
    SPEAKER_NOTES = "speaker_notes"


class SourceLocator(_Frozen):
    block_index: NonNegative  # position of the block in ParsedDocument.blocks
    section_path: tuple[str, ...] = ()  # heading texts above the block, outermost first
    table_index: NonNegative | None = None  # tables numbered in document order
    row_index: NonNegative | None = None  # rows numbered within their table
    message_index: NonNegative | None = None  # email message, 0 = first in the file
    page: Positive | None = None  # PDF page of the block's first character, 1 = first page
    page_end: Positive | None = None  # PDF page of its last character, only when after ``page``
    sheet: str | None = None  # XLSX worksheet name, as written
    cell_range: CellRange | None = None  # XLSX cells of the block within ``sheet``
    slide: Positive | None = None  # PPTX slide number in presentation order, 1 = first

    @model_validator(mode="after")
    def _check_sheet(self) -> Self:
        if self.cell_range is not None and self.sheet is None:
            raise ValueError("cell_range requires sheet")
        if self.page_end is not None:
            if self.page is None:
                raise ValueError("page_end requires page")
            if self.page_end <= self.page:
                raise ValueError("page_end must be after page")
        return self


class CitationEligibility(StrEnum):
    SOURCE_TEXT = "source_text"  # read from the file's own text; quotable verbatim
    SOURCE_VERIFIED = "source_verified"  # OCR text equal to a reviewed reference transcription
    RECOGNIZED_ONLY = "recognized_only"  # OCR text not verified; may differ from the printed page


QUOTABLE: Final = frozenset({CitationEligibility.SOURCE_TEXT, CitationEligibility.SOURCE_VERIFIED})


class AccuracyStatus(StrEnum):
    UNMEASURED = "unmeasured"
    MEASURED_PASSED = "measured_passed"  # every pre-registered accuracy target was met
    MEASURED_FAILED = "measured_failed"  # at least one target was missed


class BoundingBox(_Frozen):
    """A rectangle on one PDF page in points, origin at the page's top-left corner."""

    page: Positive
    x0: Points
    top: Points
    x1: Points
    bottom: Points

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.x0 > self.x1 or self.top > self.bottom:
            raise ValueError("a bounding box needs x0 <= x1 and top <= bottom")
        return self


class OcrEvidence(_Frozen):
    """Where an OCR block was printed and how confident the engine was. Never proof of exactness."""

    boxes: Annotated[tuple[BoundingBox, ...], Field(min_length=1)]  # one per page the block covers
    word_count: Positive
    confidence_min: Confidence
    confidence_mean: Confidence

    @model_validator(mode="after")
    def _check_confidence(self) -> Self:
        if self.confidence_min > self.confidence_mean:
            raise ValueError("confidence_min must not exceed confidence_mean")
        return self


class OcrDocumentInfo(_Frozen):
    """How a scanned document's text was recognised, and whether its accuracy was measured."""

    transcript_fingerprint: Sha256  # identifies the OCR input, settings, model and runtime
    engine: Annotated[str, Field(min_length=1)]
    model_sha256: Sha256
    accuracy_status: AccuracyStatus = AccuracyStatus.UNMEASURED
    accuracy_report_sha256: Sha256 | None = None  # the report that measured it, when measured

    @model_validator(mode="after")
    def _check_report(self) -> Self:
        measured = self.accuracy_status is not AccuracyStatus.UNMEASURED
        if measured != (self.accuracy_report_sha256 is not None):
            raise ValueError("accuracy_report_sha256 is required when, and only when, measured")
        return self


class TableCell(_Frozen):
    header: str | None  # text of the column header cell; None for header rows or unmatched columns
    text: str  # may be empty
    ref: CellRef | None = None  # XLSX cell coordinate; None for HTML and PPTX tables


class TextBlock(_Frozen):
    kind: BlockKind
    text: Annotated[str, Field(min_length=1)]
    char_start: NonNegative
    char_end: NonNegative
    locator: SourceLocator
    heading_level: Annotated[int, Field(ge=1, le=6)] | None = None
    cells: tuple[TableCell, ...] = ()
    is_header_row: bool = False
    list_depth: Positive | None = None  # 1 = top-level list
    list_ordinal: Positive | None = None  # item number in an ordered list; None for bullets
    citation_eligibility: CitationEligibility = CitationEligibility.SOURCE_TEXT
    ocr: OcrEvidence | None = None  # set for OCR text only

    @model_validator(mode="after")
    def _check_kind_fields(self) -> Self:
        if self.char_end - self.char_start != len(self.text):
            raise ValueError("char_end - char_start must equal the length of text")
        if (self.citation_eligibility is CitationEligibility.SOURCE_TEXT) != (self.ocr is None):
            raise ValueError("OCR evidence is required for OCR text and only allowed for it")
        is_heading = self.kind is BlockKind.HEADING
        is_row = self.kind is BlockKind.TABLE_ROW
        is_item = self.kind is BlockKind.LIST_ITEM
        if is_heading != (self.heading_level is not None):
            raise ValueError("heading_level is required for headings and only allowed for them")
        if is_row != bool(self.cells):
            raise ValueError("cells are required for table rows and only allowed for them")
        if self.is_header_row and not is_row:
            raise ValueError("is_header_row is only allowed for table rows")
        if is_item != (self.list_depth is not None):
            raise ValueError("list_depth is required for list items and only allowed for them")
        if self.list_ordinal is not None and not is_item:
            raise ValueError("list_ordinal is only allowed for list items")
        if is_row != (self.locator.table_index is not None and self.locator.row_index is not None):
            raise ValueError("table rows, and only table rows, need table_index and row_index")
        return self


class HeaderField(_Frozen):
    name: Annotated[str, Field(min_length=1)]
    value: str  # as written (unfolded, surrounding whitespace removed); never parsed
    pages: tuple[
        Positive, ...
    ] = ()  # PDF page furniture: pages on which this exact text is printed
    part: str | None = None  # DOCX header/footer: the package part that holds it

    @model_validator(mode="after")
    def _check_pages(self) -> Self:
        if any(
            later <= earlier for earlier, later in zip(self.pages, self.pages[1:], strict=False)
        ):
            raise ValueError("pages must be strictly increasing")
        return self


class EmailMessage(_Frozen):
    """One message of an email thread, as character spans into ``canonical_text``."""

    index: NonNegative
    headers: tuple[HeaderField, ...]  # in-body header lines of this message, in order
    char_start: NonNegative
    char_end: NonNegative
    header_start: NonNegative | None = None
    header_end: NonNegative | None = None
    body_start: NonNegative | None = None
    body_end: NonNegative | None = None

    @model_validator(mode="after")
    def _check_spans(self) -> Self:
        if self.char_start >= self.char_end:
            raise ValueError("message span must not be empty")
        for start, end in ((self.header_start, self.header_end), (self.body_start, self.body_end)):
            if (start is None) != (end is None):
                raise ValueError("span start and end must both be set or both be None")
            if (
                start is not None
                and end is not None
                and not (self.char_start <= start < end <= self.char_end)
            ):
                raise ValueError("header and body spans must lie inside the message span")
        return self


class ParsedDocument(_Frozen):
    source_format: SourceFormat
    input_sha256: Sha256  # of the exact input bytes
    parser: str
    parser_version: str
    title: str | None
    canonical_text: str
    blocks: Annotated[tuple[TextBlock, ...], Field(min_length=1)]
    # Document-level fields as written, in order: email envelope headers, OOXML core properties
    # (e.g. "dcterms:created"), PDF document information ("pdf:Title"), and running page headers
    # and footers ("page_header", "page_footer"). Never parsed or trusted as policy dates.
    headers: tuple[HeaderField, ...] = ()
    messages: tuple[EmailMessage, ...] = ()
    warnings: tuple[str, ...] = ()
    ocr: OcrDocumentInfo | None = None  # set when the text was recognised by OCR

    def quotable_block(self, start: int, end: int) -> TextBlock | None:
        """The block that wholly contains ``canonical_text[start:end]`` when that span may be
        quoted verbatim as source evidence (``source_text`` or ``source_verified``), else None.

        Empty, inverted or out-of-range spans, spans that cross a block boundary and spans of
        ``recognized_only`` OCR text are never quotable.
        """
        if not 0 <= start < end <= len(self.canonical_text):
            return None
        for block in self.blocks:
            if block.char_start <= start and end <= block.char_end:
                return block if block.citation_eligibility in QUOTABLE else None
        return None

    @model_validator(mode="after")
    def _check_offsets(self) -> Self:
        ocr_blocks = {
            b.citation_eligibility is not CitationEligibility.SOURCE_TEXT for b in self.blocks
        }
        if ocr_blocks != {self.ocr is not None}:
            raise ValueError(
                "OCR document information is required when blocks are OCR text and only then; "
                "a document is either all OCR text or all source text"
            )
        length = len(self.canonical_text)
        previous_end = 0
        for position, message in enumerate(self.messages):
            if message.index != position:
                raise ValueError(f"message index {message.index} at position {position}")
            if message.char_start < previous_end or message.char_end > length:
                raise ValueError(
                    f"message {position} overlaps another or is outside canonical_text"
                )
            previous_end = message.char_end
        previous_end = 0
        for position, block in enumerate(self.blocks):
            if block.locator.block_index != position:
                raise ValueError(f"block_index {block.locator.block_index} at position {position}")
            if block.char_end > length:
                raise ValueError(f"block {position} lies outside canonical_text")
            if block.char_start < previous_end:
                raise ValueError(f"block {position} overlaps the previous block or is out of order")
            if self.canonical_text[block.char_start : block.char_end] != block.text:
                raise ValueError(f"block {position} text differs from its canonical_text slice")
            previous_end = block.char_end
            message_index = block.locator.message_index
            if message_index is not None:
                if message_index >= len(self.messages):
                    raise ValueError(f"block {position} refers to a missing message")
                owner = self.messages[message_index]
                if not owner.char_start <= block.char_start < block.char_end <= owner.char_end:
                    raise ValueError(f"block {position} lies outside its message")
        return self
