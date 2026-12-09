"""Registry rows reconciled with document metadata (Task 10): read-only, deterministic, no rulings.

The registry (``data/registry/dms_export.csv``) is "useful, but not always complete or correct";
the documents are the source of truth, but their text may be missing, unparseable or unverified
OCR. This module compares, per registry row and field, the registry value with the document's
metadata candidates (``app.ingestion.metadata``) and records an ``Outcome``. It never decides
which value is authoritative, never resolves a conflict and never applies lifecycle changes:
field-level authority rules, change releases and discrepancy resolution are later tasks.

Selections are provisional. ``selected_value`` is the comparison form of a value only when the
evidence is undisputed: both sources agree (``agreement``), or only one source has a value
(``document_only``/``registry_only``). Conflicts, a document that disagrees with itself, values
without a comparable form and paths with several registry rows select nothing. Unverified OCR
(``recognized_only``) is never selected and never confirms the registry (decision D57).

Archive and history folders, printed archive markings and versions in file names are discrepancy
signals (``Flag``), never lifecycle evidence: they do not fill or change any field. Every registry
row is reported exactly once; a row whose document could not be read says why (``RowStatus``)
instead of reporting its metadata as missing.
"""

import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.ingestion.inventory import (
    CORPUS_RELATIVE_PATH,
    REGISTRY_RELATIVE_PATH,
    FileStatus,
    InventoryReport,
    RegistryRecord,
    build_inventory,
    load_registry,
)
from app.ingestion.metadata import (
    REGISTRY_FIELDS,
    DocumentMetadata,
    MetadataCandidate,
    MetadataField,
    extract_metadata,
    normalize,
)
from app.ingestion.models import QUOTABLE, ParsedDocument
from app.ingestion.ocr.reference import ReferencePage, load_references
from app.ingestion.ocr.scans import OCR_REQUIRED, TranscriptStoreError, load_generation_transcripts
from app.ingestion.parsers import parse_document
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.pdf_ocr_parser import parse_scanned_pdf

# Folders that hold archived or historical copies (exact path segments seen in the corpus).
HISTORY_FOLDERS: Final = frozenset(
    {"_Archive", "Archive (do not use)", "_Versions", "_page-history", "Legacy"}
)
FILENAME_VERSION: Final = re.compile(r"(?:[ -](?P<plain>v\d+)\.[^.]+$)|(?P<paren>\(v\d+\))")
DOCUMENT_ONLY_FIELDS: Final = (MetadataField.STATUS_AT_ISSUE, MetadataField.ISSUED_DATE)
STALE_TRANSCRIPT: Final = ("stale or mismatched OCR transcript", "OCR transcript has")


class Outcome(StrEnum):
    AGREE = "agree"  # document and registry give the same comparison form
    CONFLICT = "conflict"  # both have a value and they differ
    DOCUMENT_CONFLICT = "document_conflict"  # the document gives different values itself
    DOCUMENT_ONLY = "document_only"  # the registry field is blank
    REGISTRY_ONLY = "registry_only"  # no document candidate was found
    NEITHER = "neither"  # blank in the registry and no document candidate
    UNVERIFIED_OCR = "unverified_ocr"  # the only document candidates are unverified OCR text
    NOT_COMPARABLE = "not_comparable"  # no comparable form, or the values mean different things


class SelectionBasis(StrEnum):
    AGREEMENT = "agreement"
    DOCUMENT_ONLY = "document_only"
    REGISTRY_ONLY = "registry_only"
    NONE = "none"


class RowStatus(StrEnum):
    COMPARED = "compared"
    FILE_MISSING = "file_missing"
    NOT_STRUCTURALLY_VALID = "not_structurally_valid"
    PARSE_FAILED = "parse_failed"
    OCR_TRANSCRIPT_UNAVAILABLE = "ocr_transcript_unavailable"


class Flag(StrEnum):
    AMBIGUOUS_REGISTRY_ROWS = "ambiguous_registry_rows"  # several registry rows for one path
    ACTIVE_IN_HISTORY_LOCATION = "active_in_history_location"
    BLANK_STATUS_IN_HISTORY_LOCATION = "blank_status_in_history_location"
    ACTIVE_WITH_ARCHIVE_MARKING = "active_with_archive_marking"
    FILENAME_VERSION_DIFFERS_FROM_REGISTRY = "filename_version_differs_from_registry"
    FILENAME_VERSION_DIFFERS_FROM_DOCUMENT = "filename_version_differs_from_document"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FieldReconciliation(_Frozen):
    field: MetadataField
    registry_raw: str  # exactly as in the registry; "" = blank
    registry_normalized: str | None
    document_candidates: tuple[MetadataCandidate, ...]
    outcome: Outcome
    selected_value: str | None  # comparison form; provisional, never authoritative
    selection_basis: SelectionBasis


class PathSignals(_Frozen):
    history_folder: str | None  # the archive/history folder in the path, as written
    filename_version_raw: str | None  # e.g. "v2" or "(v4)", as written in the file name
    filename_version: str | None  # its comparison form
    printed_archive_markings: tuple[str, ...] = ()  # from the document's running header/footer


class RegistryRowResult(_Frozen):
    row_number: int  # 1 = first data row of the registry
    path: str
    status: RowStatus
    reason: str | None  # why the document was not compared
    parser: str | None = None
    fields: tuple[FieldReconciliation, ...] = ()  # empty unless compared
    document_only_fields: tuple[MetadataCandidate, ...] = ()  # status at issue, issued date
    path_signals: PathSignals
    flags: tuple[Flag, ...] = ()


class ReconciliationReport(_Frozen):
    reference_root: str
    registry_row_count: int
    file_count: int
    rows_by_status: dict[str, int]
    outcomes_by_field: dict[str, dict[str, int]]
    flags: dict[str, int]
    unregistered_files: tuple[str, ...]
    rows: tuple[RegistryRowResult, ...]


# --- One field and one row ------------------------------------------------------------------------


def _is_blank(raw: str) -> bool:
    return not raw.strip()


def _field_outcome(
    field: MetadataField, record: RegistryRecord, metadata: DocumentMetadata
) -> FieldReconciliation:
    registry_raw: str = getattr(record, field.value)
    registry_normalized = normalize(field, registry_raw)
    candidates = metadata.for_field(field)
    other_meaning = False
    if field is MetadataField.STATUS and not candidates:
        # An explicit status at issue is preserved, but is not the registry's lifecycle status.
        candidates = metadata.for_field(MetadataField.STATUS_AT_ISSUE)
        other_meaning = bool(candidates)
    trusted = [c for c in candidates if c.citation_eligibility in QUOTABLE]

    selected: str | None = None
    basis = SelectionBasis.NONE
    if trusted:
        # Only comparable values can disagree; others stay listed but are not compared.
        values = {c.normalized_value for c in trusted if c.normalized_value is not None}
        value = next(iter(values)) if values else None
        if len(values) > 1:
            outcome = Outcome.DOCUMENT_CONFLICT
        elif other_meaning or value is None:
            outcome = Outcome.NOT_COMPARABLE
        elif _is_blank(registry_raw):
            outcome, selected, basis = Outcome.DOCUMENT_ONLY, value, SelectionBasis.DOCUMENT_ONLY
        elif registry_normalized is None:
            outcome = Outcome.NOT_COMPARABLE
        elif registry_normalized == value:
            outcome, selected, basis = Outcome.AGREE, value, SelectionBasis.AGREEMENT
        else:
            outcome = Outcome.CONFLICT
    elif candidates:  # unverified OCR only: reported, never selected, never confirming
        outcome = Outcome.UNVERIFIED_OCR
        if registry_normalized is not None:
            selected, basis = registry_normalized, SelectionBasis.REGISTRY_ONLY
    elif _is_blank(registry_raw):
        outcome = Outcome.NEITHER
    else:
        outcome = Outcome.REGISTRY_ONLY
        if registry_normalized is not None:
            selected, basis = registry_normalized, SelectionBasis.REGISTRY_ONLY
    return FieldReconciliation(
        field=field,
        registry_raw=registry_raw,
        registry_normalized=registry_normalized,
        document_candidates=candidates,
        outcome=outcome,
        selected_value=selected,
        selection_basis=basis,
    )


def path_signals(path: str, printed_archive_markings: tuple[str, ...] = ()) -> PathSignals:
    pure = PurePosixPath(path)
    folder = next((part for part in pure.parent.parts if part in HISTORY_FOLDERS), None)
    found = FILENAME_VERSION.search(pure.name)
    raw = (found.group("plain") or found.group("paren")) if found else None
    return PathSignals(
        history_folder=folder,
        filename_version_raw=raw,
        filename_version=normalize(MetadataField.VERSION, raw.strip("()")) if raw else None,
        printed_archive_markings=printed_archive_markings,
    )


def _flags(
    record: RegistryRecord,
    signals: PathSignals,
    *,
    ambiguous: bool,
    document_versions: set[str],
) -> tuple[Flag, ...]:
    status = normalize(MetadataField.STATUS, record.status)
    registry_version = normalize(MetadataField.VERSION, record.version)
    raised = {
        Flag.AMBIGUOUS_REGISTRY_ROWS: ambiguous,
        Flag.ACTIVE_IN_HISTORY_LOCATION: signals.history_folder is not None and status == "active",
        Flag.BLANK_STATUS_IN_HISTORY_LOCATION: signals.history_folder is not None
        and status is None,
        Flag.ACTIVE_WITH_ARCHIVE_MARKING: bool(signals.printed_archive_markings)
        and status == "active",
        Flag.FILENAME_VERSION_DIFFERS_FROM_REGISTRY: signals.filename_version is not None
        and registry_version is not None
        and signals.filename_version != registry_version,
        Flag.FILENAME_VERSION_DIFFERS_FROM_DOCUMENT: signals.filename_version is not None
        and any(v != signals.filename_version for v in document_versions),
    }
    return tuple(flag for flag in Flag if raised[flag])


def reconcile_row(
    record: RegistryRecord,
    metadata: DocumentMetadata,
    *,
    ambiguous: bool = False,
    parser: str | None = None,
) -> RegistryRowResult:
    """Compare one registry row with its document's metadata candidates."""
    fields = tuple(_field_outcome(field, record, metadata) for field in REGISTRY_FIELDS)
    if ambiguous:  # no authoritative row for this path: nothing is selected
        fields = tuple(
            f.model_copy(update={"selected_value": None, "selection_basis": SelectionBasis.NONE})
            for f in fields
        )
    signals = path_signals(record.path, metadata.printed_archive_markings)
    document_versions = {
        c.normalized_value
        for c in metadata.for_field(MetadataField.VERSION)
        if c.citation_eligibility in QUOTABLE and c.normalized_value is not None
    }
    return RegistryRowResult(
        row_number=record.row_number,
        path=record.path,
        status=RowStatus.COMPARED,
        reason=None,
        parser=parser,
        fields=fields,
        document_only_fields=tuple(
            c for c in metadata.candidates if c.field in DOCUMENT_ONLY_FIELDS
        ),
        path_signals=signals,
        flags=_flags(record, signals, ambiguous=ambiguous, document_versions=document_versions),
    )


def unavailable_row(
    record: RegistryRecord, status: RowStatus, reason: str, *, ambiguous: bool = False
) -> RegistryRowResult:
    """A registry row whose document could not be compared: no field outcome is claimed."""
    if status is RowStatus.COMPARED:
        raise ValueError("an unavailable row needs a status other than compared")
    signals = path_signals(record.path)
    return RegistryRowResult(
        row_number=record.row_number,
        path=record.path,
        status=status,
        reason=reason,
        path_signals=signals,
        flags=_flags(record, signals, ambiguous=ambiguous, document_versions=set()),
    )


# --- The whole registry ---------------------------------------------------------------------------


def _requires_ocr(error: DocumentParseError) -> bool:
    # Same test as app.ingestion.ocr.scans: a PDF with no text layer on any page.
    return error.reason.startswith("no text layer on any") and error.reason.endswith(OCR_REQUIRED)


Parsed = ParsedDocument | tuple[RowStatus, str]


def _parse_scans(
    scans: Sequence[tuple[str, str, bytes]],
    transcript_dir: Path,
    references: Sequence[ReferencePage],
) -> dict[str, Parsed]:
    if not scans:
        return {}
    try:
        transcripts = load_generation_transcripts(transcript_dir, [sha for _, sha, _ in scans])
    except TranscriptStoreError as error:
        return {path: (RowStatus.OCR_TRANSCRIPT_UNAVAILABLE, str(error)) for path, _, _ in scans}
    parsed: dict[str, Parsed] = {}
    for path, sha, data in scans:
        own = [ref for ref in references if ref.source_sha256 == sha]
        try:
            parsed[path] = parse_scanned_pdf(data, transcripts[sha], own)
        except DocumentParseError as error:
            stale = error.reason.startswith(STALE_TRANSCRIPT)
            status = RowStatus.OCR_TRANSCRIPT_UNAVAILABLE if stale else RowStatus.PARSE_FAILED
            parsed[path] = (status, str(error))
    return parsed


def _count(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


@dataclass(frozen=True)
class ReferenceDocuments:
    """Every corpus file and registry row of a reference root, parsed once (read-only)."""

    inventory: InventoryReport
    records: tuple[RegistryRecord, ...]
    registry_sha256: str  # of the registry file's exact bytes
    parsed: Mapping[str, Parsed]  # by corpus path: registry paths and every corpus file


def load_reference_documents(
    reference_root: Path,
    *,
    transcript_dir: Path,
    reference_dir: Path | None = None,
) -> ReferenceDocuments:
    """Inventory the corpus, load the registry and parse every file once. Writes nothing.

    Raises ``InventoryInputError`` when the corpus or registry cannot be used, and the reference
    loader's ``ValueError`` when ``reference_dir`` holds an invalid reference transcription.
    """
    corpus = reference_root / CORPUS_RELATIVE_PATH
    registry_path = reference_root / REGISTRY_RELATIVE_PATH
    inventory = build_inventory(corpus, registry_path)
    records = load_registry(registry_path)
    registry_sha256 = hashlib.sha256(registry_path.read_bytes()).hexdigest()
    references = load_references(reference_dir) if reference_dir is not None else []
    entries = {entry.path: entry for entry in inventory.entries}

    parsed: dict[str, Parsed] = {}
    scans: list[tuple[str, str, bytes]] = []
    paths = [record.path for record in records] + [entry.path for entry in inventory.entries]
    for path in dict.fromkeys(paths):
        entry = entries.get(path)
        if entry is None:
            parsed[path] = (RowStatus.FILE_MISSING, "no corpus file at this registry path")
            continue
        if (
            entry.status is not FileStatus.STRUCTURALLY_VALID
            or entry.source_format is None
            or entry.sha256 is None
        ):
            reason = f"{entry.status.value}: {entry.reason}"
            parsed[path] = (RowStatus.NOT_STRUCTURALLY_VALID, reason)
            continue
        try:
            data = (corpus / path).read_bytes()
        except OSError as error:
            parsed[path] = (RowStatus.PARSE_FAILED, f"could not be read ({type(error).__name__})")
            continue
        try:
            parsed[path] = parse_document(entry.source_format, data)
        except DocumentParseError as error:
            if entry.sha256 is not None and _requires_ocr(error):
                scans.append((path, entry.sha256, data))
            else:
                parsed[path] = (RowStatus.PARSE_FAILED, str(error))
    parsed.update(_parse_scans(scans, transcript_dir, references))
    return ReferenceDocuments(
        inventory=inventory, records=records, registry_sha256=registry_sha256, parsed=parsed
    )


def reconcile_documents(
    documents: ReferenceDocuments, reference_root: Path
) -> ReconciliationReport:
    """Reconcile every registry row with its already parsed document."""
    records = documents.records
    rows_per_path = Counter(record.path for record in records)
    rows: list[RegistryRowResult] = []
    for record in records:
        result = documents.parsed[record.path]
        ambiguous = rows_per_path[record.path] > 1
        if isinstance(result, ParsedDocument):
            rows.append(
                reconcile_row(
                    record, extract_metadata(result), ambiguous=ambiguous, parser=result.parser
                )
            )
        else:
            status, reason = result
            rows.append(unavailable_row(record, status, reason, ambiguous=ambiguous))

    outcomes: dict[str, Counter[str]] = {field.value: Counter() for field in REGISTRY_FIELDS}
    for row in rows:
        for item in row.fields:
            outcomes[item.field.value][item.outcome.value] += 1
    return ReconciliationReport(
        reference_root=str(reference_root),
        registry_row_count=len(records),
        file_count=documents.inventory.file_count,
        rows_by_status=_count([row.status.value for row in rows]),
        outcomes_by_field={name: dict(sorted(c.items())) for name, c in outcomes.items()},
        flags=_count([flag.value for row in rows for flag in row.flags]),
        unregistered_files=documents.inventory.unregistered_files,
        rows=tuple(rows),
    )


def reconcile_reference_root(
    reference_root: Path,
    *,
    transcript_dir: Path,
    reference_dir: Path | None = None,
) -> ReconciliationReport:
    """Reconcile every registry row with its document. Reads only; writes nothing.

    Raises ``InventoryInputError`` when the corpus or registry cannot be used, and the reference
    loader's ``ValueError`` when ``reference_dir`` holds an invalid reference transcription.
    """
    documents = load_reference_documents(
        reference_root, transcript_dir=transcript_dir, reference_dir=reference_dir
    )
    return reconcile_documents(documents, reference_root)
