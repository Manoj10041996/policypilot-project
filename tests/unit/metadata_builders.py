"""Small hand-made documents and registry rows for the metadata extraction and reconciliation tests.

Documents are built with the parsers' own ``assemble`` so offsets and locators are real. Nothing is
read from the supplied corpus.
"""

import hashlib
from dataclasses import replace

from app.ingestion.inventory import RegistryRecord, SourceFormat
from app.ingestion.models import (
    BlockKind,
    BoundingBox,
    CitationEligibility,
    HeaderField,
    OcrDocumentInfo,
    OcrEvidence,
    ParsedDocument,
    TableCell,
)
from app.ingestion.parsers.base import PendingBlock, assemble

SHA = hashlib.sha256(b"synthetic document").hexdigest()
FINGERPRINT = hashlib.sha256(b"synthetic transcript").hexdigest()
HEADER = "Harborline Bank, N.A. — Internal Use Only · POL-001 · Version 3"
FOOTER = "POL-001 v3 · Uncontrolled when printed · Owner: Dana Whitfield"
OCR_EVIDENCE = OcrEvidence(
    boxes=(BoundingBox(page=1, x0=1.0, top=1.0, x1=2.0, bottom=2.0),),
    word_count=1,
    confidence_min=90.0,
    confidence_mean=95.0,
)


def heading(text: str) -> PendingBlock:
    return PendingBlock(kind=BlockKind.HEADING, text=text, heading_level=1)


def para(text: str) -> PendingBlock:
    return PendingBlock(kind=BlockKind.PARAGRAPH, text=text)


def row(
    label: str, value: str, *, table: int = 0, index: int = 1, header: bool = False
) -> PendingBlock:
    return PendingBlock(
        kind=BlockKind.TABLE_ROW,
        text=f"{label} | {value}",
        cells=(TableCell(header=None, text=label), TableCell(header=None, text=value)),
        is_header_row=header,
        table_index=table,
        row_index=index,
    )


def control_table(*pairs: tuple[str, str], table: int = 0) -> list[PendingBlock]:
    """A "Document Control" table: a bold "Field | Value" header row, then one row per field."""
    rows = [row("Field", "Value", table=table, index=0, header=True)]
    rows += [row(k, v, table=table, index=i) for i, (k, v) in enumerate(pairs, start=1)]
    return rows


def filler(count: int) -> list[PendingBlock]:
    return [para(f"Body paragraph {n}.") for n in range(count)]


def document(
    *pending: PendingBlock,
    headers: tuple[HeaderField, ...] = (),
    ocr: bool = False,
    source_format: SourceFormat = SourceFormat.DOCX,
) -> ParsedDocument:
    blocks_in = list(pending)
    if ocr:
        blocks_in = [
            replace(
                block, citation_eligibility=CitationEligibility.RECOGNIZED_ONLY, ocr=OCR_EVIDENCE
            )
            for block in blocks_in
        ]
    text, blocks = assemble(blocks_in)
    return ParsedDocument(
        source_format=source_format,
        input_sha256=SHA,
        parser="pdf-ocr" if ocr else "synthetic",
        parser_version="1",
        title=None,
        canonical_text=text,
        blocks=blocks,
        headers=headers,
        ocr=(
            OcrDocumentInfo(
                transcript_fingerprint=FINGERPRINT, engine="tesseract", model_sha256=SHA
            )
            if ocr
            else None
        ),
    )


def furniture(header: str = HEADER, footer: str = FOOTER) -> tuple[HeaderField, ...]:
    return (
        HeaderField(name="page_header", value=header, part="word/header1.xml"),
        HeaderField(name="page_footer", value=footer, part="word/footer1.xml"),
    )


def record(**values: object) -> RegistryRecord:
    defaults: dict[str, object] = {
        "row_number": 1,
        "path": "policy-portal/Policies/POL-001 Consumer Error Resolution Policy v3.pdf",
        "source_system": "PolicyHub",
        "doc_id": "POL-001",
        "title": "Consumer Error Resolution Policy",
        "version": "3",
        "status": "active",
        "effective_date": "2022-03-01",
        "owner": "Dana Whitfield",
        "last_modified": "2022-03-30",
    }
    return RegistryRecord.model_validate({**defaults, **values})
