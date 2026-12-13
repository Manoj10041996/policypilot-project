"""Records stored in, and read from, the SQLite version catalog (``app.storage.catalog``).

The logical identity of a document version is ``(doc_id, version)``, encoded as the key
``"{doc_id}@v{version}"`` (``@`` cannot occur in a document ID). A file path is only a locator and
a SHA-256 identifies bytes, never identity.

Three kinds of fact are kept apart:

* **Path mappings** say which file was found at a path, from which ingestion event until which
  event. Closing a mapping (the path now holds another file) says nothing about whether the
  version it pointed to is retired or superseded.
* **Validity** of a version (``valid_from``/``valid_to``, half-open ``[from, to)``, and its
  lifecycle ``status``) comes only from metadata evidence; unknown stays ``None``.
* **Retrieval eligibility** is not decided here. Every version is ``undetermined`` unless its
  identity is in collision, which blocks it. No value meaning "eligible" exists yet: lifecycle
  rules (and normalisation/fingerprinting, Task 11) must come first.

Everything selected here is provisional: confirmation says whether two independent sources agree
(``confirmed``), one source gave the value (``provisional``), the sources disagree (``disputed``)
or nothing is known (``unknown``). The authority tier is a provisional label from a fixed prefix
table and is not used to resolve conflicts.
"""

import re
from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from app.ingestion.inventory import FileStatus, RegistryRecord, SourceFormat
from app.ingestion.reconciliation import RegistryRowResult

DOC_ID: Final = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*$")  # as app.schemas.DocId
ISO_DATE: Final = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
SHA256: Final = r"^[0-9a-f]{64}$"


def version_key(doc_id: str, version: int) -> str:
    """The storage key of a document version, e.g. ``POL-001@v3``."""
    if len(doc_id) > 64 or not DOC_ID.fullmatch(doc_id):
        raise ValueError(f"not a document ID: {doc_id!r}")
    if version < 1:
        raise ValueError(f"version must be a positive integer, not {version}")
    return f"{doc_id}@v{version}"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EventKind(StrEnum):
    BASELINE_SNAPSHOT = "baseline_snapshot"  # the supplied corpus and registry as one snapshot
    RELEASE_EVENT = "release_event"  # one line of a release's events.jsonl


class ParseStatus(StrEnum):
    PARSED = "parsed"
    PARSE_FAILED = "parse_failed"
    OCR_TRANSCRIPT_UNAVAILABLE = "ocr_transcript_unavailable"
    NOT_PARSED = "not_parsed"  # not structurally valid, unsupported or unreadable


class IdentityStatus(StrEnum):
    RESOLVED = "resolved"  # the file is a location of one version
    COLLISION = "collision"  # the file claims a key that other bytes also claim
    UNRESOLVED = "unresolved"  # no complete identity evidence
    AMBIGUOUS_PATH = "ambiguous_path"  # several registry rows describe this one file


class Confirmation(StrEnum):
    CONFIRMED = "confirmed"  # registry and document agree
    PROVISIONAL = "provisional"  # a single source gave the value
    DISPUTED = "disputed"  # the sources disagree; nothing selected
    UNKNOWN = "unknown"  # no usable value; nothing selected


class VersionIdentityState(StrEnum):
    CONFIRMED = "confirmed"  # at least one location has registry and document agreeing
    PROVISIONAL = "provisional"
    COLLISION = "collision"


class RetrievalEligibility(StrEnum):
    UNDETERMINED = "undetermined"  # lifecycle rules have not been applied yet
    BLOCKED_IDENTITY_COLLISION = "blocked_identity_collision"


class IssueKind(StrEnum):
    IDENTITY_COLLISION = "identity_collision"
    AMBIGUOUS_REGISTRY_ROWS = "ambiguous_registry_rows"
    UNRESOLVED_IDENTITY = "unresolved_identity"
    FILE_UNAVAILABLE = "file_unavailable"  # missing, not structurally valid or not parsed


class CloseReason(StrEnum):
    REPLACED_AT_PATH = "replaced_at_path"  # another file now occupies the path
    REMOVED_FROM_PATH = "removed_from_path"  # reserved for release DELETE events


class RegisterOutcome(StrEnum):
    CREATED = "created"
    ALREADY_PRESENT = "already_present"  # same key, same canonical text: nothing changed
    COLLISION = "collision"  # same key, other text: existing content kept, version blocked


class CatalogField(StrEnum):
    """Version metadata kept with its evidence (registry columns, apart from identity)."""

    TITLE = "title"
    STATUS = "status"
    EFFECTIVE_DATE = "effective_date"
    OWNER = "owner"
    SOURCE_SYSTEM = "source_system"


class AuthorityTier(StrEnum):
    """The architecture's order: policy > standard > procedure > job aid > wiki/FAQ/email."""

    POLICY = "policy"
    STANDARD = "standard"
    PROCEDURE = "procedure"
    JOB_AID = "job_aid"
    WIKI_FAQ_EMAIL = "wiki_faq_email"
    UNCLASSIFIED = "unclassified"


class Classification(_Frozen):
    document_type: str
    authority_tier: AuthorityTier
    basis: str  # where the classification came from; always provisional for now


class FieldEvidence(_Frozen):
    row_number: int  # registry row (1 = first data row)
    outcome: str  # Task 10 outcome, or "registry_value" for the source system
    selection_basis: str
    selected_value: str | None  # Task 10 comparison form (titles, owners, statuses case-folded)
    registry_raw: str  # the registry value exactly as supplied; "" = blank


class FieldValue(_Frozen):
    field: CatalogField
    selected_value: str | None
    confirmation: Confirmation
    evidence: tuple[FieldEvidence, ...]

    @model_validator(mode="after")
    def _check_selection(self) -> Self:
        selects = self.confirmation in {Confirmation.CONFIRMED, Confirmation.PROVISIONAL}
        if selects != (self.selected_value is not None):
            raise ValueError("a value is selected exactly when it is confirmed or provisional")
        date = self.selected_value if self.field is CatalogField.EFFECTIVE_DATE else None
        if date is not None and not ISO_DATE.fullmatch(date):
            raise ValueError("a selected effective date must be YYYY-MM-DD")
        return self


class VersionRecord(_Frozen):
    doc_id: str
    version: int = Field(ge=1)
    identity_state: VersionIdentityState
    classification: Classification
    fields: tuple[FieldValue, ...]  # one per CatalogField, in CatalogField order
    valid_to: str | None = None  # never inferred; set only from explicit evidence
    published_at: str | None = None  # when the version became known; None = unknown

    @model_validator(mode="after")
    def _check(self) -> Self:
        version_key(self.doc_id, self.version)
        if tuple(f.field for f in self.fields) != tuple(CatalogField):
            raise ValueError("fields must hold each CatalogField once, in order")
        if self.valid_to is not None:
            if not ISO_DATE.fullmatch(self.valid_to):
                raise ValueError("valid_to must be YYYY-MM-DD")
            if self.valid_from is not None and self.valid_from >= self.valid_to:
                raise ValueError("valid_from must be before valid_to")
        return self

    @property
    def key(self) -> str:
        return version_key(self.doc_id, self.version)

    def field(self, name: CatalogField) -> FieldValue:
        return self.fields[tuple(CatalogField).index(name)]

    @property
    def status(self) -> str | None:
        return self.field(CatalogField.STATUS).selected_value

    @property
    def valid_from(self) -> str | None:
        return self.field(CatalogField.EFFECTIVE_DATE).selected_value


class IngestionEvent(_Frozen):
    event_id: str = Field(min_length=1)
    kind: EventKind
    source: str  # what was ingested, e.g. the reference root or a release folder
    input_digest: str = Field(pattern=SHA256)  # of the inputs (registry and file hashes)
    plan_digest: str = Field(pattern=SHA256)  # of everything the event wrote
    emitted_at: str | None  # as supplied by the source; None = unknown
    recorded_at: str  # when the catalog recorded the event (UTC)


class SourceFile(_Frozen):
    path: str  # POSIX path relative to the corpus root (the target path for releases)
    system: str | None
    source_format: SourceFormat | None
    size_bytes: int | None
    source_sha256: str | None = Field(None, pattern=SHA256)
    inventory_status: FileStatus
    parse_status: ParseStatus
    reason: str | None


class MappingIdentity(_Frozen):
    status: IdentityStatus
    version_key: str | None
    confirmation: Confirmation | None  # set only for resolved mappings
    doc_id_candidate: str | None = None
    doc_id_basis: str | None = None
    version_candidate: int | None = None
    version_basis: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        keyed = self.status in {IdentityStatus.RESOLVED, IdentityStatus.COLLISION}
        if keyed != (self.version_key is not None):
            raise ValueError("resolved and collision mappings, and only they, have a version key")
        if (self.status is IdentityStatus.RESOLVED) != (self.confirmation is not None):
            raise ValueError("confirmation is set exactly for resolved mappings")
        if self.confirmation not in {None, Confirmation.CONFIRMED, Confirmation.PROVISIONAL}:
            raise ValueError("an identity is confirmed or provisional")
        return self


class Issue(_Frozen):
    kind: IssueKind
    path: str
    version_key: str | None
    detail: str
    evidence: dict[str, JsonValue]


class LineageLink(_Frozen):
    from_key: str
    relation: Literal["supersedes"]
    to_key: str
    basis: str
    event_id: str


# --- Read models ----------------------------------------------------------------------------------


class StoredVersion(_Frozen):
    record: VersionRecord
    retrieval_eligibility: RetrievalEligibility
    text_id: int | None
    first_event_id: str

    @property
    def key(self) -> str:
        return self.record.key

    @property
    def identity_state(self) -> VersionIdentityState:
        return self.record.identity_state

    @property
    def status(self) -> str | None:
        return self.record.status

    @property
    def valid_from(self) -> str | None:
        return self.record.valid_from

    @property
    def valid_to(self) -> str | None:
        return self.record.valid_to

    @property
    def published_at(self) -> str | None:
        return self.record.published_at


class PathMapping(_Frozen):
    mapping_id: int
    path: str
    file_id: int
    text_id: int | None
    version_key: str | None
    identity_status: IdentityStatus
    confirmation: Confirmation | None
    doc_id_candidate: str | None
    doc_id_basis: str | None
    version_candidate: int | None
    version_basis: str | None
    opened_by_event: str
    closed_by_event: str | None
    close_reason: CloseReason | None


class StoredIssue(_Frozen):
    issue_id: int
    event_id: str
    file_id: int | None
    issue: Issue


class StoredSourceFile(_Frozen):
    file_id: int
    event_id: str
    file: SourceFile
    text_id: int | None
    parser: str | None

    @property
    def path(self) -> str:
        return self.file.path

    @property
    def source_sha256(self) -> str | None:
        return self.file.source_sha256

    @property
    def parse_status(self) -> ParseStatus:
        return self.file.parse_status


class StoredRegistryRow(_Frozen):
    event_id: str
    row_number: int
    record: RegistryRecord
    file_id: int | None
    result: RegistryRowResult


class AppliedRelease(_Frozen):
    """A change release recorded in a release state (schema 2)."""

    release: int = Field(ge=1)
    name: str
    digest: str = Field(pattern=SHA256)  # of the release's event lines and payload hashes


class StoredReleaseEvent(_Frozen):
    """One applied line of a release's ``events.jsonl``, kept as supplied."""

    event_id: str = Field(min_length=1)
    release: int = Field(ge=1)
    line_number: int = Field(ge=1)
    action: str
    version_key: str | None  # the version the event acted on; None when the path holds none
    path: str
    effective_from: str
    event_json: str
