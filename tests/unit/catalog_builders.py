"""Synthetic registry rows, documents and Task 10 results for the version-catalog tests.

Task 10 results are produced by the real ``reconcile_row``/``extract_metadata`` functions over
hand-made documents, so identity evidence (selections, bases, outcomes, candidates) is exactly what
the catalog receives from the corpus. Nothing is read from the supplied corpus.
"""

import hashlib

from app.ingestion.identity import RowEvidence
from app.ingestion.inventory import FileStatus, RegistryRecord, SourceFormat
from app.ingestion.metadata import extract_metadata
from app.ingestion.models import ParsedDocument
from app.ingestion.reconciliation import RowStatus, reconcile_row, unavailable_row
from app.storage.catalog_models import ParseStatus, SourceFile
from tests.unit.metadata_builders import control_table, document, filler, para, record


def sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def controlled_document(
    *pairs: tuple[str, str], body: str = "Body.", ocr: bool = False
) -> ParsedDocument:
    """A document with a "Document Control" table (front matter) and one body paragraph."""
    return document(*control_table(*pairs), para(body), *filler(2), ocr=ocr)


def for_file(parsed: ParsedDocument, source_sha256: str) -> ParsedDocument:
    """The same parsed document, attributed to the file whose bytes have ``source_sha256``."""
    return ParsedDocument.model_validate({**parsed.model_dump(), "input_sha256": source_sha256})


def registry(
    path: str,
    row_number: int,
    *,
    doc_id: str = "",
    version: str = "",
    status: str = "",
    effective_date: str = "",
    owner: str = "",
    title: str = "",
    source_system: str = "PolicyHub",
) -> RegistryRecord:
    return record(
        row_number=row_number,
        path=path,
        doc_id=doc_id,
        version=version,
        status=status,
        effective_date=effective_date,
        owner=owner,
        title=title,
        source_system=source_system,
    )


def compared(
    registry_record: RegistryRecord, parsed: ParsedDocument, *, ambiguous: bool = False
) -> RowEvidence:
    result = reconcile_row(
        registry_record, extract_metadata(parsed), ambiguous=ambiguous, parser=parsed.parser
    )
    return RowEvidence(registry_record, result)


def not_compared(registry_record: RegistryRecord, reason: str) -> RowEvidence:
    return RowEvidence(
        registry_record, unavailable_row(registry_record, RowStatus.PARSE_FAILED, reason)
    )


def source_file(
    path: str,
    source_sha256: str,
    *,
    parse_status: ParseStatus = ParseStatus.PARSED,
    reason: str | None = None,
    source_format: SourceFormat = SourceFormat.DOCX,
) -> SourceFile:
    return SourceFile(
        path=path,
        system=path.split("/", 1)[0],
        source_format=source_format,
        size_bytes=100,
        source_sha256=source_sha256,
        inventory_status=FileStatus.STRUCTURALLY_VALID,
        parse_status=parse_status,
        reason=reason,
    )
