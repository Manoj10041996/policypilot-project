"""Scanned PDFs: build a ``ParsedDocument`` from a stored OCR transcript.

Recognition happens in the OCR container (``app.ingestion.ocr``); this parser runs anywhere. It
refuses a transcript that is stale or mismatched (other input bytes, page count, settings, engine,
model, thread limit, package list or recognition code) instead of using it silently. Blocks come
from ``app.ingestion.ocr.layout``.

Citation eligibility: every block is ``recognized_only`` unless a *reviewed* reference
transcription verifies it; then it is ``source_verified``. A reference verifies only when it was
read from the same input bytes and the same page image that was recognised, and its blocks (table
rows with cells joined by " | ") are aligned one-to-one, in reading order, with the page's blocks
of the same kind and character-for-character the same text. ``ParsedDocument.quotable_block``
then tells whether a span may be quoted verbatim. OCR confidence is recorded in ``OcrEvidence``
and never changes eligibility. Accuracy status is ``unmeasured`` unless a matching
``AccuracyRecord`` (same transcript fingerprint and parser version) is supplied. ``parse_pdf`` is
unchanged and still refuses scans with "OCR required".
"""

import difflib
import io
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import pdfplumber

from app.ingestion.inventory import SourceFormat, check_structure
from app.ingestion.models import (
    AccuracyStatus,
    BlockKind,
    BoundingBox,
    CitationEligibility,
    HeaderField,
    OcrDocumentInfo,
    OcrEvidence,
    ParsedDocument,
)
from app.ingestion.ocr.layout import LayoutBlock, layout_document
from app.ingestion.ocr.models import OcrTranscript, transcript_problems
from app.ingestion.ocr.reference import ReferencePage
from app.ingestion.parsers.base import (
    CELL_SEPARATOR,
    DocumentParseError,
    PendingBlock,
    assemble,
    load_error,
    sha256_hex,
)

PARSER_NAME: Final = "pdf-ocr"
PARSER_VERSION: Final = "2"  # 2: verification bound to the page image, one-to-one in reading order
SOURCE_FORMAT: Final = SourceFormat.PDF
OCR_WARNING: Final = (
    "text recognised by OCR; blocks are recognized_only (may differ from the printed page) "
    "unless verified against a reviewed reference transcription"
)


@dataclass(frozen=True, slots=True)
class AccuracyRecord:
    """The outcome of an accuracy run for one transcript, from its report."""

    status: AccuracyStatus
    report_sha256: str
    transcript_fingerprint: str
    parser_version: str


def _reference_items(ref: ReferencePage) -> list[tuple[str, str]]:
    """The reference page as (kind, text) in reading order; table rows joined like OCR rows."""
    items: list[tuple[str, str]] = []
    for block in ref.blocks:
        if block.rows is not None:
            items.extend(
                (BlockKind.TABLE_ROW.value, CELL_SEPARATOR.join(row)) for row in block.rows
            )
        elif block.text is not None:
            items.append((block.kind, block.text))
    return items


def _verified_blocks(
    blocks: Sequence[LayoutBlock],
    transcript: OcrTranscript,
    references: Sequence[ReferencePage],
) -> set[int]:
    """Positions in ``blocks`` that a reviewed reference verifies.

    A reference counts only when it is reviewed and was read from the very page image that was
    recognised. Its blocks are aligned with the page's recognised blocks one-to-one and in reading
    order (difflib's matching blocks over exactly equal (kind, text) pairs, which never cross), so
    one reference block verifies at most one recognised block, at the same place in reading order.
    """
    verified: set[int] = set()
    for ref in references:
        if not ref.reviewed or ref.page > len(transcript.pages):
            continue
        if ref.image_sha256 != transcript.pages[ref.page - 1].image_sha256:
            continue
        positions = [i for i, block in enumerate(blocks) if block.page == ref.page]
        recognised = [(blocks[i].kind.value, blocks[i].text) for i in positions]
        matcher = difflib.SequenceMatcher(a=_reference_items(ref), b=recognised, autojunk=False)
        for match in matcher.get_matching_blocks():
            verified.update(positions[match.b + offset] for offset in range(match.size))
    return verified


def _evidence(block: LayoutBlock) -> OcrEvidence:
    words = block.words
    boxes = [
        BoundingBox(
            page=block.page,
            x0=min(w.pdf_box.x0 for w in words),
            top=min(w.pdf_box.y0 for w in words),
            x1=max(w.pdf_box.x1 for w in words),
            bottom=max(w.pdf_box.y1 for w in words),
        )
    ]
    confidences = [w.confidence for w in words]
    return OcrEvidence(
        boxes=tuple(boxes),
        word_count=len(words),
        confidence_min=min(confidences),
        confidence_mean=max(statistics.fmean(confidences), min(confidences)),  # float rounding
    )


def _info_and_pages(data: bytes) -> tuple[list[HeaderField], int]:
    reason = check_structure(SOURCE_FORMAT, data)
    if reason is not None:
        raise DocumentParseError(SOURCE_FORMAT, reason)
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            info = [
                HeaderField(name=f"pdf:{key}", value=value.strip())
                for key, value in pdf.metadata.items()
                if isinstance(value, str) and value.strip()
            ]
            return info, len(pdf.pages)
    except Exception as error:  # pdfminer raises many undocumented exception types
        raise load_error(SOURCE_FORMAT, error) from error


def parse_scanned_pdf(
    data: bytes,
    transcript: OcrTranscript,
    references: Sequence[ReferencePage] = (),
    accuracy: AccuracyRecord | None = None,
) -> ParsedDocument:
    """Parse a scanned PDF from its OCR transcript. Raises ``DocumentParseError`` with a reason."""
    input_sha256 = sha256_hex(data)
    info, page_count = _info_and_pages(data)
    problems = transcript_problems(transcript, input_sha256)
    if problems:
        raise DocumentParseError(
            SOURCE_FORMAT, f"stale or mismatched OCR transcript: {'; '.join(problems)}"
        )
    if len(transcript.pages) != page_count:
        raise DocumentParseError(
            SOURCE_FORMAT,
            f"OCR transcript has {len(transcript.pages)} pages but the PDF has {page_count}",
        )
    if any(ref.source_sha256 != input_sha256 for ref in references):
        raise ValueError("a reference transcription belongs to another input")
    if accuracy is not None and (
        accuracy.transcript_fingerprint != transcript.fingerprint
        or accuracy.parser_version != PARSER_VERSION
    ):
        raise ValueError("the accuracy record belongs to another transcript or parser version")

    layout = layout_document(transcript)
    verified = _verified_blocks(layout.blocks, transcript, references)
    pending = [
        PendingBlock(
            kind=block.kind,
            text=block.text,
            section_path=block.section_path,
            heading_level=block.heading_level,
            cells=block.cells,
            is_header_row=block.is_header_row,
            table_index=block.table_index,
            row_index=block.row_index,
            list_depth=1 if block.kind is BlockKind.LIST_ITEM else None,
            list_ordinal=block.list_ordinal,
            page=block.page,
            citation_eligibility=(
                CitationEligibility.SOURCE_VERIFIED
                if position in verified
                else CitationEligibility.RECOGNIZED_ONLY
            ),
            ocr=_evidence(block),
        )
        for position, block in enumerate(layout.blocks)
    ]
    if not pending:
        raise DocumentParseError(SOURCE_FORMAT, "OCR recognised no text on any page")
    canonical_text, blocks = assemble(pending)

    furniture: dict[tuple[str, str], list[int]] = {}
    for item in layout.furniture:
        pages = furniture.setdefault((item.name, item.text), [])
        if item.page not in pages:
            pages.append(item.page)
    headers = [
        *info,
        *(
            HeaderField(name=name, value=value, pages=tuple(pages))
            for (name, value), pages in furniture.items()
        ),
    ]
    with_text = {block.page for block in layout.blocks}
    warnings = [OCR_WARNING] + [
        f"page {page.number}: OCR recognised no body text"
        for page in transcript.pages
        if page.number not in with_text
    ]
    runtime = transcript.fingerprint_input.runtime
    title = next((field.value for field in info if field.name == "pdf:Title"), None)
    return ParsedDocument(
        source_format=SOURCE_FORMAT,
        input_sha256=input_sha256,
        parser=PARSER_NAME,
        parser_version=PARSER_VERSION,
        title=title,
        canonical_text=canonical_text,
        blocks=blocks,
        headers=tuple(headers),
        warnings=tuple(warnings),
        ocr=OcrDocumentInfo(
            transcript_fingerprint=transcript.fingerprint,
            engine=runtime.tesseract_version,
            model_sha256=runtime.model_sha256,
            accuracy_status=accuracy.status if accuracy else AccuracyStatus.UNMEASURED,
            accuracy_report_sha256=accuracy.report_sha256 if accuracy else None,
        ),
    )
