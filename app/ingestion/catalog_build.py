"""Build the baseline version catalog from the reference root (corpus + registry snapshot).

Two steps, kept apart so the rules can be tested without a database:

1. ``plan_baseline`` (pure): from every physical file (with its parsed document, if any) and
   every registry row (with its Task 10 result), decide each file's identity, group files that
   claim the same ``(doc_id, version)``, detect collisions (same key, different bytes), combine
   each version's metadata over all its rows, and list every issue. Nothing is guessed: files
   without complete identity evidence stay unresolved with their canonical text.
2. ``write_plan``: write the plan through ``VersionCatalog`` inside one transaction.

``build_catalog`` publishes safely: it never modifies the reference root; it refuses to replace a
catalog that already holds a different baseline (``BaselineConflictError``); it returns
``unchanged`` and writes nothing when the same baseline is already recorded; otherwise it writes
into a temporary copy next to the target, checks integrity (SQLite, foreign keys, every text
hash) and only then atomically replaces the target. On any failure the previous catalog is left
byte-identical and the temporary file is removed.

Out of scope here (later tasks): release events, lifecycle and retrieval eligibility, closing
validity intervals and the rule table.

The readiness report also fingerprints every file's text under the normalization rules (Task 11,
``app.ingestion.normalization``). The catalog itself stores canonical text only.
"""

import hashlib
import json
import os
import sqlite3
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, NamedTuple

from pydantic import BaseModel, ConfigDict, JsonValue, computed_field

from app.ingestion.chunking import ChunkConfig, chunk_blocks
from app.ingestion.identity import RowEvidence, classify, combine_field, file_identity
from app.ingestion.inventory import FileStatus, InventoryEntry
from app.ingestion.models import QUOTABLE, ParsedDocument
from app.ingestion.normalization import (
    NORMALIZATION_VERSION,
    content_preserved,
    fingerprint,
    normalize_text,
)
from app.ingestion.reconciliation import (
    ReferenceDocuments,
    RowStatus,
    load_reference_documents,
    reconcile_documents,
)
from app.storage.catalog import CatalogError, VersionCatalog
from app.storage.catalog_models import (
    CatalogField,
    Confirmation,
    EventKind,
    IdentityStatus,
    IngestionEvent,
    Issue,
    IssueKind,
    MappingIdentity,
    ParseStatus,
    RegisterOutcome,
    SourceFile,
    VersionIdentityState,
    VersionRecord,
)

BASELINE_SOURCE: Final = "data/corpus + data/registry/dms_export.csv"
PARSE_STATUS: Final = {
    RowStatus.PARSE_FAILED: ParseStatus.PARSE_FAILED,
    RowStatus.OCR_TRANSCRIPT_UNAVAILABLE: ParseStatus.OCR_TRANSCRIPT_UNAVAILABLE,
}


class BaselineConflictError(CatalogError):
    """The catalog already holds a different baseline; replacing it would erase history."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FileInput(NamedTuple):
    file: SourceFile
    document: ParsedDocument | None  # None when the file was not parsed


class PlannedFile(_Frozen):
    file: SourceFile
    document: ParsedDocument | None
    identity: MappingIdentity
    issues: tuple[Issue, ...]


class PlannedVersion(_Frozen):
    record: VersionRecord
    text_path: str | None  # the file whose text is the version's text; None in collision


class BaselinePlan(_Frozen):
    event_id: str
    source: str
    input_digest: str
    plan_digest: str
    files: tuple[PlannedFile, ...]
    rows: tuple[RowEvidence, ...]
    versions: tuple[PlannedVersion, ...]
    row_issues: tuple[Issue, ...]  # registry rows whose path has no corpus file


# --- Planning (pure) ------------------------------------------------------------------------------


def _rows_of(rows: Sequence[RowEvidence]) -> list[JsonValue]:
    return [row.record.row_number for row in rows]


def _file_issues(
    planned: FileInput,
    identity: MappingIdentity,
    rows: Sequence[RowEvidence],
    same_content: list[JsonValue],
) -> tuple[Issue, ...]:
    path = planned.file.path
    if planned.document is None:
        return (
            Issue(
                kind=IssueKind.FILE_UNAVAILABLE,
                path=path,
                version_key=None,
                detail=planned.file.reason or planned.file.parse_status.value,
                evidence={
                    "registry_rows": _rows_of(rows),
                    "parse_status": planned.file.parse_status.value,
                },
            ),
        )
    if identity.status is IdentityStatus.AMBIGUOUS_PATH:
        return (
            Issue(
                kind=IssueKind.AMBIGUOUS_REGISTRY_ROWS,
                path=path,
                version_key=None,
                detail=f"{len(rows)} registry rows describe this one file; no identity assigned",
                evidence={
                    "registry_rows": _rows_of(rows),
                    "registry_identities": [
                        {"doc_id": r.record.doc_id, "version": r.record.version} for r in rows
                    ],
                },
            ),
        )
    if identity.status is IdentityStatus.UNRESOLVED:
        if not rows:
            detail = "file has no registry row; no identity evidence"
        elif identity.doc_id_candidate is None:
            detail = "no usable document ID in the registry or the document"
        elif identity.version_candidate is None:
            detail = "no usable version in the registry or the document"
        else:
            detail = "the selected document ID is not a valid document ID"
        return (
            Issue(
                kind=IssueKind.UNRESOLVED_IDENTITY,
                path=path,
                version_key=None,
                detail=detail,
                evidence={
                    "registry_rows": _rows_of(rows),
                    "doc_id_candidate": identity.doc_id_candidate,
                    "doc_id_basis": identity.doc_id_basis,
                    "version_candidate": identity.version_candidate,
                    "version_basis": identity.version_basis,
                    "same_content_as": same_content,
                },
            ),
        )
    return ()


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_baseline(
    files: Sequence[FileInput],
    rows: Sequence[RowEvidence],
    *,
    input_digest: str,
    source: str = BASELINE_SOURCE,
) -> BaselinePlan:
    """Decide every file's identity, every version and every issue of one snapshot."""
    ordered = sorted(files, key=lambda f: f.file.path)
    rows_by_path: dict[str, list[RowEvidence]] = defaultdict(list)
    for row in rows:
        rows_by_path[row.record.path].append(row)

    identities: dict[str, MappingIdentity] = {}
    for item in ordered:
        path = item.file.path
        if item.document is None:
            identities[path] = MappingIdentity(
                status=IdentityStatus.UNRESOLVED, version_key=None, confirmation=None
            )
        else:
            identities[path] = file_identity(path, rows_by_path.get(path, []))

    claims: dict[str, list[FileInput]] = defaultdict(list)
    for item in ordered:
        key = identities[item.file.path].version_key
        if key is not None:
            claims[key].append(item)
    collisions = {k for k, c in claims.items() if len({i.file.source_sha256 for i in c}) > 1}
    sha_to_keys: dict[str | None, list[JsonValue]] = defaultdict(list)
    for key, claimants in claims.items():
        if key not in collisions:
            sha_to_keys[claimants[0].file.source_sha256].append(key)

    versions: list[PlannedVersion] = []
    for key in sorted(claims):
        claimants = claims[key]
        first = identities[claimants[0].file.path]
        assert first.doc_id_candidate is not None and first.version_candidate is not None
        version_rows = [r for c in claimants for r in rows_by_path[c.file.path]]
        version_rows.sort(key=lambda r: r.record.row_number)
        if key in collisions:
            state = VersionIdentityState.COLLISION
        elif any(identities[c.file.path].confirmation is Confirmation.CONFIRMED for c in claimants):
            state = VersionIdentityState.CONFIRMED
        else:
            state = VersionIdentityState.PROVISIONAL
        record = VersionRecord(
            doc_id=first.doc_id_candidate,
            version=first.version_candidate,
            identity_state=state,
            classification=classify(first.doc_id_candidate),
            fields=tuple(combine_field(field, version_rows) for field in CatalogField),
        )
        text_path = None if key in collisions else claimants[0].file.path
        versions.append(PlannedVersion(record=record, text_path=text_path))

    planned_files: list[PlannedFile] = []
    for item in ordered:
        path = item.file.path
        identity = identities[path]
        path_rows = rows_by_path.get(path, [])
        issues = _file_issues(
            item, identity, path_rows, sha_to_keys.get(item.file.source_sha256, [])
        )
        claimed = identity.version_key
        if claimed is not None and claimed in collisions:
            identity = identity.model_copy(
                update={"status": IdentityStatus.COLLISION, "confirmation": None}
            )
            claimants = claims[claimed]
            issues = (
                Issue(
                    kind=IssueKind.IDENTITY_COLLISION,
                    path=path,
                    version_key=identity.version_key,
                    detail=f"{len(claimants)} files with different bytes claim "
                    f"{identity.version_key}; none is trusted",
                    evidence={
                        "claimants": [
                            {
                                "path": c.file.path,
                                "sha256": c.file.source_sha256,
                                "registry_rows": _rows_of(rows_by_path[c.file.path]),
                                "doc_id_basis": identities[c.file.path].doc_id_basis,
                                "version_basis": identities[c.file.path].version_basis,
                            }
                            for c in claimants
                        ]
                    },
                ),
            )
        planned_files.append(
            PlannedFile(file=item.file, document=item.document, identity=identity, issues=issues)
        )

    file_paths = {item.file.path for item in ordered}
    row_issues = tuple(
        Issue(
            kind=IssueKind.FILE_UNAVAILABLE,
            path=path,
            version_key=None,
            detail="no corpus file at this registry path",
            evidence={"registry_rows": _rows_of(path_rows)},
        )
        for path, path_rows in sorted(rows_by_path.items())
        if path not in file_paths
    )
    ordered_rows = tuple(sorted(rows, key=lambda r: r.record.row_number))
    payload = {
        "source": source,
        "input_digest": input_digest,
        "files": [
            {
                "file": f.file.model_dump(mode="json"),
                "text": None
                if f.document is None
                else {
                    "canonical_sha256": hashlib.sha256(
                        f.document.canonical_text.encode("utf-8")
                    ).hexdigest(),
                    "document_sha256": hashlib.sha256(
                        f.document.model_dump_json().encode("utf-8")
                    ).hexdigest(),
                },
                "identity": f.identity.model_dump(mode="json"),
                "issues": [i.model_dump(mode="json") for i in f.issues],
            }
            for f in planned_files
        ],
        "rows": [
            [r.record.model_dump(mode="json"), r.result.model_dump(mode="json")]
            for r in ordered_rows
        ],
        "versions": [v.model_dump(mode="json") for v in versions],
        "row_issues": [i.model_dump(mode="json") for i in row_issues],
    }
    return BaselinePlan(
        event_id=f"baseline:{input_digest[:16]}",
        source=source,
        input_digest=input_digest,
        plan_digest=_digest(payload),
        files=tuple(planned_files),
        rows=ordered_rows,
        versions=tuple(versions),
        row_issues=row_issues,
    )


def write_plan(catalog: VersionCatalog, plan: BaselinePlan, *, recorded_at: str) -> None:
    """Write a baseline plan. Call inside ``catalog.transaction()``: all or nothing."""
    event_id = plan.event_id
    catalog.add_event(
        IngestionEvent(
            event_id=event_id,
            kind=EventKind.BASELINE_SNAPSHOT,
            source=plan.source,
            input_digest=plan.input_digest,
            plan_digest=plan.plan_digest,
            emitted_at=None,  # the supplied snapshot states no publication time
            recorded_at=recorded_at,
        )
    )
    file_ids: dict[str, int] = {}
    text_ids: dict[str, int | None] = {}
    for planned in plan.files:
        text_id = catalog.add_text(planned.document) if planned.document is not None else None
        text_ids[planned.file.path] = text_id
        file_ids[planned.file.path] = catalog.add_source_file(event_id, planned.file, text_id)
    for row in plan.rows:
        catalog.add_registry_row(event_id, row, file_ids.get(row.record.path))
    for version in plan.versions:
        text_id = text_ids[version.text_path] if version.text_path is not None else None
        outcome = catalog.register_version(version.record, text_id, event_id)
        if outcome is not RegisterOutcome.CREATED:
            raise BaselineConflictError(
                f"{version.record.key} already exists in this catalog ({outcome.value}); a "
                "baseline must be the first record of its versions"
            )
    for planned in plan.files:
        catalog.map_path(file_ids[planned.file.path], planned.identity, event_id)
    for planned in plan.files:
        for issue in planned.issues:
            catalog.record_issue(event_id, issue, file_ids[planned.file.path])
    for issue in plan.row_issues:
        catalog.record_issue(event_id, issue, None)


# --- Summary --------------------------------------------------------------------------------------


class BuildOutcome(StrEnum):
    CREATED = "created"
    UNCHANGED = "unchanged"


class FileCounts(_Frozen):
    total: int
    by_identity_status: dict[str, int]
    by_parse_status: dict[str, int]


class RowCounts(_Frozen):
    total: int
    by_outcome: dict[str, int]


class VersionCounts(_Frozen):
    total: int
    by_identity_state: dict[str, int]
    by_authority_tier: dict[str, int]
    by_retrieval_eligibility: dict[str, int]
    with_recognized_only_text: int  # D57: OCR text that may only locate candidates


class IssueRecord(_Frozen):
    kind: str
    path: str
    version_key: str | None
    detail: str


class BuildSummary(_Frozen):
    outcome: BuildOutcome
    catalog_file: str
    event_id: str
    recorded_at: str
    files: FileCounts
    registry_rows: RowCounts
    versions: VersionCounts
    issues_by_kind: dict[str, int]
    issues: tuple[IssueRecord, ...]
    unregistered_files: tuple[str, ...]


def _counts(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def summarize(
    catalog: VersionCatalog, event_id: str, outcome: BuildOutcome, name: str
) -> BuildSummary:
    """Accounting of one event: every file, every registry row, every version and issue."""
    event = catalog.event(event_id)
    assert event is not None
    files = [f for f in catalog.source_files() if f.event_id == event_id]
    mapping_by_file = {m.file_id: m for m in catalog.mappings()}
    rows = [r for r in catalog.registry_rows() if r.event_id == event_id]
    file_by_id = {f.file_id: f for f in files}
    row_outcomes: list[str] = []
    for row in rows:
        stored = file_by_id.get(row.file_id) if row.file_id is not None else None
        if stored is None or stored.parse_status is not ParseStatus.PARSED:
            row_outcomes.append("file_unavailable")
        else:
            row_outcomes.append(mapping_by_file[stored.file_id].identity_status.value)
    versions = [v for v in catalog.versions() if v.first_event_id == event_id]
    recognized_only = sum(
        1
        for v in versions
        if v.text_id is not None
        and catalog.weakest_eligibility(v.text_id).value == "recognized_only"
    )
    issues = [i for i in catalog.issues() if i.event_id == event_id]
    registered = {row.record.path for row in rows}
    return BuildSummary(
        outcome=outcome,
        catalog_file=name,
        event_id=event_id,
        recorded_at=event.recorded_at,
        files=FileCounts(
            total=len(files),
            by_identity_status=_counts(
                [mapping_by_file[f.file_id].identity_status.value for f in files]
            ),
            by_parse_status=_counts([f.parse_status.value for f in files]),
        ),
        registry_rows=RowCounts(total=len(rows), by_outcome=_counts(row_outcomes)),
        versions=VersionCounts(
            total=len(versions),
            by_identity_state=_counts([v.identity_state.value for v in versions]),
            by_authority_tier=_counts(
                [v.record.classification.authority_tier.value for v in versions]
            ),
            by_retrieval_eligibility=_counts([v.retrieval_eligibility.value for v in versions]),
            with_recognized_only_text=recognized_only,
        ),
        issues_by_kind=_counts([i.issue.kind.value for i in issues]),
        issues=tuple(
            IssueRecord(
                kind=i.issue.kind.value,
                path=i.issue.path,
                version_key=i.issue.version_key,
                detail=i.issue.detail,
            )
            for i in issues
        ),
        unregistered_files=tuple(sorted(f.path for f in files if f.path not in registered)),
    )


# --- Whole build ----------------------------------------------------------------------------------


def _source_file(entry: InventoryEntry, parsed: object) -> SourceFile:
    if isinstance(parsed, ParsedDocument):
        status, reason = ParseStatus.PARSED, None
    elif entry.status is not FileStatus.STRUCTURALLY_VALID:
        status, reason = ParseStatus.NOT_PARSED, f"{entry.status.value}: {entry.reason}"
    else:
        row_status, reason = parsed if isinstance(parsed, tuple) else (None, "not parsed")
        status = PARSE_STATUS.get(row_status, ParseStatus.NOT_PARSED)
    return SourceFile(
        path=entry.path,
        system=entry.system,
        source_format=entry.source_format,
        size_bytes=entry.size_bytes,
        source_sha256=entry.sha256,
        inventory_status=entry.status,
        parse_status=status,
        reason=reason,
    )


def _remove(path: Path) -> None:
    for candidate in (path, path.with_name(path.name + "-journal")):
        candidate.unlink(missing_ok=True)


def plan_reference_documents(documents: ReferenceDocuments, reference_root: Path) -> BaselinePlan:
    """The baseline plan of already parsed reference documents. Pure: writes nothing, so the
    build and the readiness check derive their digests from exactly the same code."""
    report = reconcile_documents(documents, reference_root)
    rows = [
        RowEvidence(record, result)
        for record, result in zip(documents.records, report.rows, strict=True)
    ]
    files = [
        FileInput(
            _source_file(entry, documents.parsed.get(entry.path)),
            parsed
            if isinstance(parsed := documents.parsed.get(entry.path), ParsedDocument)
            else None,
        )
        for entry in documents.inventory.entries
    ]
    input_digest = _digest(
        {
            "registry_sha256": documents.registry_sha256,
            "files": sorted([e.path, e.sha256] for e in documents.inventory.entries),
        }
    )
    return plan_baseline(files, rows, input_digest=input_digest)


def build_catalog(
    reference_root: Path,
    catalog_path: Path,
    *,
    transcript_dir: Path,
    reference_dir: Path | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> BuildSummary:
    """Record the reference root's baseline in the catalog at ``catalog_path`` (see module doc)."""
    documents = load_reference_documents(
        reference_root, transcript_dir=transcript_dir, reference_dir=reference_dir
    )
    plan = plan_reference_documents(documents, reference_root)

    if catalog_path.exists():
        with VersionCatalog.open(catalog_path) as existing:
            baselines = [e for e in existing.events() if e.kind is EventKind.BASELINE_SNAPSHOT]
            if baselines:
                held = baselines[0]
                if (held.input_digest, held.plan_digest) == (plan.input_digest, plan.plan_digest):
                    return summarize(
                        existing, held.event_id, BuildOutcome.UNCHANGED, catalog_path.name
                    )
                raise BaselineConflictError(
                    f"{catalog_path.name} already holds baseline {held.event_id} (recorded "
                    f"{held.recorded_at}); this build differs (inputs or parsed results "
                    "changed). Replacing it would erase recorded history: build into a new "
                    "catalog path instead."
                )

    temporary = catalog_path.with_name(f".{catalog_path.name}.{uuid.uuid4().hex}.building")
    try:
        if catalog_path.exists():
            source = sqlite3.connect(catalog_path)
            target = sqlite3.connect(temporary)
            try:
                source.backup(target)
            finally:
                source.close()
                target.close()
        with VersionCatalog.open(temporary) as catalog:
            with catalog.transaction():
                write_plan(catalog, plan, recorded_at=now().isoformat())
            catalog.check_integrity()
            summary = summarize(catalog, plan.event_id, BuildOutcome.CREATED, catalog_path.name)
        os.replace(temporary, catalog_path)
    except BaseException:
        _remove(temporary)
        raise
    return summary


# --- Corpus readiness (Task 20): reconcile files and versions, validate every parser -----------


class VersionClass(StrEnum):
    """How a catalog version is treated by corpus ingestion (never decided by lifecycle status)."""

    INDEXABLE_CONFIRMED = "indexable_confirmed"
    INDEXABLE_PROVISIONAL = "indexable_provisional"  # identity from a single source: review first
    BLOCKED_COLLISION = "blocked_collision"
    NO_TEXT = "no_text"
    NO_QUOTABLE_TEXT = "no_quotable_text"  # blank, or only recognized_only OCR text (D57)


_INDEXABLE: Final = frozenset(
    {VersionClass.INDEXABLE_CONFIRMED, VersionClass.INDEXABLE_PROVISIONAL}
)
_NOT_PARSED_OUTCOMES: Final = frozenset({"parsed_text", "ocr_only"})


def classify_version(
    identity_state: VersionIdentityState, document: ParsedDocument | None
) -> VersionClass:
    """The ingestion class of one version. A provisional identity is never silently treated as
    eligible (ingestion rules Â§4), and OCR-only text is never quotable evidence (D57)."""
    if identity_state is VersionIdentityState.COLLISION:
        return VersionClass.BLOCKED_COLLISION
    if document is None:
        return VersionClass.NO_TEXT
    if not document.canonical_text.strip() or not any(
        block.citation_eligibility in QUOTABLE for block in document.blocks
    ):
        return VersionClass.NO_QUOTABLE_TEXT
    if identity_state is VersionIdentityState.PROVISIONAL:
        return VersionClass.INDEXABLE_PROVISIONAL
    return VersionClass.INDEXABLE_CONFIRMED


def _classified(catalog: VersionCatalog) -> list[tuple[str, VersionClass]]:
    result: list[tuple[str, VersionClass]] = []
    for version in catalog.versions():
        document = None if version.text_id is None else catalog.text_document(version.text_id)
        result.append((version.key, classify_version(version.identity_state, document)))
    return result


def select_versions(catalog_path: Path, *, include_provisional: bool = False) -> tuple[str, ...]:
    """The version keys corpus ingestion would index, in catalog order. Provisional identities
    are included only on explicit request."""
    allowed = {VersionClass.INDEXABLE_CONFIRMED}
    if include_provisional:
        allowed.add(VersionClass.INDEXABLE_PROVISIONAL)
    with VersionCatalog.open(catalog_path) as catalog:
        return tuple(key for key, cls in _classified(catalog) if cls in allowed)


class FileProblem(_Frozen):
    path: str
    outcome: str
    reason: str | None


class UnversionedFile(_Frozen):
    path: str
    identity_status: str
    doc_id_candidate: str | None


class BaselineCheck(_Frozen):
    event_id: str | None
    catalog_input_digest: str | None
    fresh_input_digest: str
    catalog_plan_digest: str | None
    fresh_plan_digest: str

    @computed_field  # type: ignore[prop-decorator]
    @property
    def matches(self) -> bool:
        return (self.catalog_input_digest, self.catalog_plan_digest) == (
            self.fresh_input_digest,
            self.fresh_plan_digest,
        )


class FileReconciliation(_Frozen):
    """Physical files (not versions): disk against catalog, parse outcome, link to versions."""

    discovered: int
    catalog_files: int
    only_on_disk: tuple[str, ...]
    only_in_catalog: tuple[str, ...]
    sha_mismatches: tuple[str, ...]
    text_mismatches: tuple[str, ...]
    parse_outcomes: dict[str, int]
    parse_problems: tuple[FileProblem, ...]
    ocr_only_paths: tuple[str, ...]
    identity_status: dict[str, int]
    linked_to_version: int
    unversioned: tuple[UnversionedFile, ...]
    duplicate_content_groups: int
    duplicate_extra_files: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def accounted(self) -> bool:
        """Every file is in exactly one parse outcome and is either linked or unversioned."""
        return (
            sum(self.parse_outcomes.values()) == self.discovered
            and self.linked_to_version + len(self.unversioned) == self.catalog_files
            and self.discovered == self.catalog_files
            and not (
                self.only_on_disk
                or self.only_in_catalog
                or self.sha_mismatches
                or self.text_mismatches
            )
        )


class ExcludedVersion(_Frozen):
    version_key: str
    version_class: str


class VersionReconciliation(_Frozen):
    """Logical document versions (not files), with their own inventory and totals."""

    total: int
    by_class: dict[str, int]
    by_identity_state: dict[str, int]
    by_retrieval_eligibility: dict[str, int]  # informational: index time never filters on it
    excluded: tuple[ExcludedVersion, ...]  # collisions, no text, no quotable text
    locations: int  # files carrying a version key; duplicates and copies included
    versions_with_extra_locations: int
    partially_excluded_ocr: int  # indexable versions that also hold recognized_only blocks
    chunks_confirmed: int
    chunks_provisional: int
    chunk_failures: tuple[str, ...]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def accounted(self) -> bool:
        return sum(self.by_class.values()) == self.total and not self.chunk_failures


class DuplicateCandidate(_Frozen):
    """Files whose normalized text is equal. A lead for review only: nothing is merged."""

    normalized_sha256: str
    paths: tuple[str, ...]
    version_keys: tuple[str, ...]  # every identity the paths carry; unversioned paths add none
    byte_identical: bool


class NormalizationReport(_Frozen):
    """Every baseline file's extracted text under the current normalization rules."""

    rules_version: str
    files: int  # files with extracted text, each fingerprinted
    changed: int  # whose normalized text differs from the canonical text
    by_format: dict[str, int]
    unverified_ocr: int  # fingerprinted files whose text is not quotable evidence
    content_digest: str  # over every file's path and three hashes
    duplicate_candidates: tuple[DuplicateCandidate, ...]
    failures: tuple[str, ...]  # paths where normalizing emptied or changed the content

    @computed_field  # type: ignore[prop-decorator]
    @property
    def accounted(self) -> bool:
        return sum(self.by_format.values()) == self.files and not self.failures


def normalization_report(catalog: VersionCatalog) -> NormalizationReport:
    """Fingerprint the baseline texts stored in ``catalog``. Reads only; deterministic."""
    baselines = [e for e in catalog.events() if e.kind is EventKind.BASELINE_SNAPSHOT]
    event_id = baselines[0].event_id if baselines else None
    keys = {m.file_id: m.version_key for m in catalog.mappings()}
    formats: Counter[str] = Counter()
    groups: defaultdict[str, list[tuple[str, str, str | None]]] = defaultdict(list)
    rows: list[tuple[str, str, str, str]] = []
    failures: list[str] = []
    changed = unverified = 0
    for stored in sorted(catalog.source_files(), key=lambda f: f.file.path):
        if stored.event_id != event_id or stored.text_id is None:
            continue
        document = catalog.text_document(stored.text_id)
        path = stored.file.path
        view = normalize_text(document.canonical_text).text
        hashes = fingerprint(document)
        formats[document.source_format.value] += 1
        changed += view != document.canonical_text
        unverified += not any(b.citation_eligibility in QUOTABLE for b in document.blocks)
        if not view or not content_preserved(document.canonical_text, view):
            failures.append(path)
        rows.append((path, hashes.source_sha256, hashes.canonical_sha256, hashes.normalized_sha256))
        groups[hashes.normalized_sha256].append(
            (path, hashes.source_sha256, keys.get(stored.file_id))
        )
    return NormalizationReport(
        rules_version=NORMALIZATION_VERSION,
        files=len(rows),
        changed=changed,
        by_format=dict(sorted(formats.items())),
        unverified_ocr=unverified,
        content_digest=_digest({"rules_version": NORMALIZATION_VERSION, "files": rows}),
        duplicate_candidates=tuple(
            DuplicateCandidate(
                normalized_sha256=digest,
                paths=tuple(path for path, _, _ in members),
                version_keys=tuple(sorted({key for _, _, key in members if key})),
                byte_identical=len({source for _, source, _ in members}) == 1,
            )
            for digest, members in sorted(groups.items())
            if len(members) > 1
        ),
        failures=tuple(failures),
    )


class CorpusReadiness(_Frozen):
    reference_root: str
    catalog_file: str
    baseline: BaselineCheck
    files: FileReconciliation
    versions: VersionReconciliation
    normalization: NormalizationReport

    @computed_field  # type: ignore[prop-decorator]
    @property
    def reconciled(self) -> bool:
        return (
            self.baseline.matches
            and self.files.accounted
            and self.versions.accounted
            and self.normalization.accounted
            and self.versions.locations == self.files.linked_to_version
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def parsers_clean(self) -> bool:
        return not self.files.parse_problems

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        return self.reconciled and self.parsers_clean

    @computed_field  # type: ignore[prop-decorator]
    @property
    def digest(self) -> str:
        """Identity of the reconciled content (machine paths and timestamps excluded)."""
        return _digest(
            self.model_dump(mode="json", exclude={"digest", "reference_root", "catalog_file"})
        )


def _file_outcome(entry: InventoryEntry, parsed: object) -> tuple[str, str | None]:
    """One file's parse outcome from the fresh inventory and parse, with the reason."""
    if entry.status is not FileStatus.STRUCTURALLY_VALID or entry.source_format is None:
        if entry.status is FileStatus.EMPTY:
            return "empty_file", entry.reason
        if entry.status is FileStatus.UNSUPPORTED_FORMAT:
            return "unsupported", entry.reason
        return "not_structurally_valid", f"{entry.status.value}: {entry.reason}"
    if isinstance(parsed, ParsedDocument):
        if not parsed.canonical_text.strip():
            return "empty_text", "the parser produced no text"
        if not any(block.citation_eligibility in QUOTABLE for block in parsed.blocks):
            return "ocr_only", None
        return "parsed_text", None
    status, reason = parsed if isinstance(parsed, tuple) else (None, "not parsed")
    if status is RowStatus.OCR_TRANSCRIPT_UNAVAILABLE:
        return "ocr_transcript_unavailable", reason
    return "parse_failed", reason


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_reconciliation(
    documents: ReferenceDocuments, catalog: VersionCatalog, event_id: str | None
) -> FileReconciliation:
    entries = {e.path: e for e in documents.inventory.entries}
    stored = {f.path: f for f in catalog.source_files() if f.event_id == event_id}
    mapping_by_file = {m.file_id: m for m in catalog.mappings()}

    outcomes: Counter[str] = Counter()
    problems: list[FileProblem] = []
    ocr_only: list[str] = []
    sha_mismatches: list[str] = []
    text_mismatches: list[str] = []
    for path, entry in sorted(entries.items()):
        parsed = documents.parsed.get(path)
        outcome, reason = _file_outcome(entry, parsed)
        outcomes[outcome] += 1
        if outcome == "ocr_only":
            ocr_only.append(path)
        elif outcome not in _NOT_PARSED_OUTCOMES:
            problems.append(FileProblem(path=path, outcome=outcome, reason=reason))
        held = stored.get(path)
        if held is None:
            continue
        if held.source_sha256 != entry.sha256:
            sha_mismatches.append(path)
        fresh = _sha256(parsed.canonical_text) if isinstance(parsed, ParsedDocument) else None
        kept = (
            None
            if held.text_id is None
            else _sha256(catalog.text_document(held.text_id).canonical_text)
        )
        if fresh != kept:
            text_mismatches.append(path)

    identity: Counter[str] = Counter()
    unversioned: list[UnversionedFile] = []
    linked = 0
    for path, held in sorted(stored.items()):
        mapping = mapping_by_file.get(held.file_id)
        if mapping is None:
            unversioned.append(
                UnversionedFile(path=path, identity_status="unmapped", doc_id_candidate=None)
            )
            continue
        identity[mapping.identity_status.value] += 1
        if mapping.version_key is None:
            unversioned.append(
                UnversionedFile(
                    path=path,
                    identity_status=mapping.identity_status.value,
                    doc_id_candidate=mapping.doc_id_candidate,
                )
            )
        else:
            linked += 1
    groups = documents.inventory.identical_content_groups
    return FileReconciliation(
        discovered=documents.inventory.file_count,
        catalog_files=len(stored),
        only_on_disk=tuple(sorted(set(entries) - set(stored))),
        only_in_catalog=tuple(sorted(set(stored) - set(entries))),
        sha_mismatches=tuple(sha_mismatches),
        text_mismatches=tuple(text_mismatches),
        parse_outcomes=dict(sorted(outcomes.items())),
        parse_problems=tuple(problems),
        ocr_only_paths=tuple(ocr_only),
        identity_status=dict(sorted(identity.items())),
        linked_to_version=linked,
        unversioned=tuple(unversioned),
        duplicate_content_groups=len(groups),
        duplicate_extra_files=sum(len(g.paths) - 1 for g in groups),
    )


def _version_reconciliation(
    catalog: VersionCatalog, chunk_config: ChunkConfig
) -> VersionReconciliation:
    classes: Counter[str] = Counter()
    states: Counter[str] = Counter()
    eligibility: Counter[str] = Counter()
    excluded: list[ExcludedVersion] = []
    chunks = {VersionClass.INDEXABLE_CONFIRMED: 0, VersionClass.INDEXABLE_PROVISIONAL: 0}
    failures: list[str] = []
    locations = 0
    extra = 0
    partial_ocr = 0
    for version in catalog.versions():
        document = None if version.text_id is None else catalog.text_document(version.text_id)
        cls = classify_version(version.identity_state, document)
        classes[cls.value] += 1
        states[version.identity_state.value] += 1
        eligibility[version.retrieval_eligibility.value] += 1
        count = len(catalog.mappings_for(version.key))
        locations += count
        extra += count > 1
        if cls not in _INDEXABLE:
            excluded.append(ExcludedVersion(version_key=version.key, version_class=cls.value))
            continue
        assert document is not None
        found = chunk_blocks(document, chunk_config)
        verbatim = all(c.text and document.canonical_text[c.start : c.end] == c.text for c in found)
        if not found or not verbatim:
            failures.append(version.key)
        chunks[cls] += len(found)
        partial_ocr += any(b.citation_eligibility not in QUOTABLE for b in document.blocks)
    return VersionReconciliation(
        total=sum(classes.values()),
        by_class=dict(sorted(classes.items())),
        by_identity_state=dict(sorted(states.items())),
        by_retrieval_eligibility=dict(sorted(eligibility.items())),
        excluded=tuple(excluded),
        locations=locations,
        versions_with_extra_locations=extra,
        partially_excluded_ocr=partial_ocr,
        chunks_confirmed=chunks[VersionClass.INDEXABLE_CONFIRMED],
        chunks_provisional=chunks[VersionClass.INDEXABLE_PROVISIONAL],
        chunk_failures=tuple(failures),
    )


def catalog_baseline_digests(catalog_path: Path) -> tuple[str, str] | None:
    """The ``(input_digest, plan_digest)`` the catalog recorded for its baseline, or ``None``."""
    with VersionCatalog.open(catalog_path) as catalog:
        for event in catalog.events():
            if event.kind is EventKind.BASELINE_SNAPSHOT:
                return event.input_digest, event.plan_digest
    return None


def corpus_readiness(
    reference_root: Path,
    catalog_path: Path,
    *,
    transcript_dir: Path,
    chunk_config: ChunkConfig,
    reference_dir: Path | None = None,
) -> CorpusReadiness:
    """Re-parse the whole reference corpus offline and reconcile it with the catalog baseline.

    Files and versions are reconciled independently: physical files against the disk (hash,
    parse outcome, link to a version), logical versions against the catalog (class, locations,
    verbatim chunks). Reads only; writes nothing; makes no network or model call.
    """
    if not catalog_path.is_file():
        raise CatalogError(f"{catalog_path.name} does not exist; build the catalog first")
    documents = load_reference_documents(
        reference_root, transcript_dir=transcript_dir, reference_dir=reference_dir
    )
    plan = plan_reference_documents(documents, reference_root)
    with VersionCatalog.open(catalog_path) as catalog:
        baselines = [e for e in catalog.events() if e.kind is EventKind.BASELINE_SNAPSHOT]
        held = baselines[0] if baselines else None
        event_id = held.event_id if held else None
        return CorpusReadiness(
            reference_root=str(reference_root),
            catalog_file=catalog_path.name,
            baseline=BaselineCheck(
                event_id=event_id,
                catalog_input_digest=held.input_digest if held else None,
                fresh_input_digest=plan.input_digest,
                catalog_plan_digest=held.plan_digest if held else None,
                fresh_plan_digest=plan.plan_digest,
            ),
            files=_file_reconciliation(documents, catalog, event_id),
            versions=_version_reconciliation(catalog, chunk_config),
            normalization=normalization_report(catalog),
        )
