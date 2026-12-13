"""SQLite version catalog: document versions, their provenance, path history and canonical text.

One SQLite file holds nine tables (see ``SCHEMA``):

* ``ingestion_events`` -- each snapshot or release event, with the source's ``emitted_at`` (``NULL``
  when unknown) kept apart from the catalog's own ``recorded_at``.
* ``source_texts`` -- the exact canonical text of a parsed file, its SHA-256 (checked on every
  read) and the rest of the parsed document (blocks, offsets, locators, citation eligibility, OCR
  provenance) as JSON. Identical bytes parsed by the same parser are stored once.
* ``source_files`` -- every physical file seen by an event: path, bytes hash, parse outcome.
* ``registry_rows`` -- every registry row exactly as supplied, with its full Task 10 result.
* ``document_versions`` -- one row per ``(doc_id, version)``: identity state, canonical text,
  validity, status, provisional classification and retrieval eligibility.
* ``version_fields`` -- each version's metadata value with its confirmation and row evidence.
* ``path_mappings`` -- which file (and which version, if resolved) a path held, from which event
  until which event. A path has at most one open mapping.
* ``identity_issues`` -- collisions, ambiguous paths, unresolved identities, unavailable files.
* ``lineage_links`` -- explicit "supersedes" links between versions, with their basis.

A release state (a staged copy of the baseline catalog) is schema 2 and adds two tables:
``releases`` and ``release_events``, the applied change releases and their lines. The baseline
catalog stays schema 1.

Safety: foreign keys are on; CHECK constraints keep states consistent; every write must run
inside ``transaction()`` (all or nothing); history is append-only -- triggers refuse deleting
rows and rewriting identities or text, so a mistaken rebuild cannot silently erase history. The
only updates allowed are closing an open path mapping and moving a version into collision.
"""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self

from app.ingestion.identity import RowEvidence
from app.ingestion.inventory import RegistryRecord
from app.ingestion.models import CitationEligibility, ParsedDocument
from app.ingestion.reconciliation import RegistryRowResult
from app.storage.catalog_models import (
    AppliedRelease,
    AuthorityTier,
    CatalogField,
    Classification,
    CloseReason,
    Confirmation,
    FieldEvidence,
    FieldValue,
    IdentityStatus,
    IngestionEvent,
    Issue,
    IssueKind,
    LineageLink,
    MappingIdentity,
    ParseStatus,
    PathMapping,
    RegisterOutcome,
    RetrievalEligibility,
    SourceFile,
    StoredIssue,
    StoredRegistryRow,
    StoredReleaseEvent,
    StoredSourceFile,
    StoredVersion,
    VersionIdentityState,
    VersionRecord,
)

SCHEMA_VERSION: Final = 1
RELEASE_SCHEMA_VERSION: Final = 2
DATE_GLOB: Final = "'[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'"
# Weakest first: a document's weakest block decides what its text may be used for (D57).
ELIGIBILITY_ORDER: Final = (
    CitationEligibility.RECOGNIZED_ONLY,
    CitationEligibility.SOURCE_VERIFIED,
    CitationEligibility.SOURCE_TEXT,
)


def _values(enum: Any) -> str:
    return ", ".join(f"'{member.value}'" for member in enum)


SCHEMA: Final = f"""
CREATE TABLE ingestion_events (
    event_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('baseline_snapshot', 'release_event')),
    source TEXT NOT NULL,
    input_digest TEXT NOT NULL CHECK (length(input_digest) = 64),
    plan_digest TEXT NOT NULL CHECK (length(plan_digest) = 64),
    emitted_at TEXT,
    recorded_at TEXT NOT NULL
) STRICT;

CREATE TABLE source_texts (
    text_id INTEGER PRIMARY KEY,
    source_sha256 TEXT NOT NULL CHECK (length(source_sha256) = 64),
    parser TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    canonical_sha256 TEXT NOT NULL CHECK (length(canonical_sha256) = 64),
    canonical_text TEXT NOT NULL,
    document_json TEXT NOT NULL,
    weakest_eligibility TEXT NOT NULL
        CHECK (weakest_eligibility IN ({_values(CitationEligibility)})),
    UNIQUE (source_sha256, parser, parser_version)
) STRICT;

CREATE TABLE source_files (
    file_id INTEGER PRIMARY KEY,
    event_id TEXT NOT NULL REFERENCES ingestion_events (event_id),
    path TEXT NOT NULL,
    system TEXT,
    source_format TEXT,
    size_bytes INTEGER CHECK (size_bytes IS NULL OR size_bytes >= 0),
    source_sha256 TEXT CHECK (source_sha256 IS NULL OR length(source_sha256) = 64),
    inventory_status TEXT NOT NULL,
    parse_status TEXT NOT NULL
        CHECK (parse_status IN ({_values(ParseStatus)})),
    reason TEXT,
    text_id INTEGER REFERENCES source_texts (text_id),
    UNIQUE (event_id, path),
    CHECK ((parse_status = 'parsed') = (text_id IS NOT NULL))
) STRICT;

CREATE TABLE registry_rows (
    event_id TEXT NOT NULL REFERENCES ingestion_events (event_id),
    row_number INTEGER NOT NULL CHECK (row_number >= 1),
    path TEXT NOT NULL,
    record_json TEXT NOT NULL,
    file_id INTEGER REFERENCES source_files (file_id),
    reconciliation_status TEXT NOT NULL,
    reconciliation_json TEXT NOT NULL,
    PRIMARY KEY (event_id, row_number)
) STRICT;

CREATE TABLE document_versions (
    version_key TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    version INTEGER NOT NULL CHECK (version >= 1),
    identity_state TEXT NOT NULL CHECK (identity_state IN ({_values(VersionIdentityState)})),
    text_id INTEGER REFERENCES source_texts (text_id),
    status TEXT,
    valid_from TEXT CHECK (valid_from IS NULL OR valid_from GLOB {DATE_GLOB}),
    valid_to TEXT CHECK (valid_to IS NULL OR valid_to GLOB {DATE_GLOB}),
    published_at TEXT,
    document_type TEXT NOT NULL,
    authority_tier TEXT NOT NULL CHECK (authority_tier IN ({_values(AuthorityTier)})),
    classification_basis TEXT NOT NULL,
    retrieval_eligibility TEXT NOT NULL
        CHECK (retrieval_eligibility IN ({_values(RetrievalEligibility)})),
    first_event_id TEXT NOT NULL REFERENCES ingestion_events (event_id),
    UNIQUE (doc_id, version),
    CHECK (version_key = doc_id || '@v' || version),
    CHECK (valid_from IS NULL OR valid_to IS NULL OR valid_from < valid_to),
    CHECK ((identity_state = 'collision') = (retrieval_eligibility = 'blocked_identity_collision')),
    CHECK (identity_state = 'collision' OR text_id IS NOT NULL)
) STRICT;

CREATE TABLE version_fields (
    version_key TEXT NOT NULL REFERENCES document_versions (version_key),
    field TEXT NOT NULL CHECK (field IN ({_values(CatalogField)})),
    selected_value TEXT,
    confirmation TEXT NOT NULL CHECK (confirmation IN ({_values(Confirmation)})),
    evidence_json TEXT NOT NULL,
    PRIMARY KEY (version_key, field),
    CHECK ((selected_value IS NOT NULL) = (confirmation IN ('confirmed', 'provisional')))
) STRICT;

CREATE TABLE path_mappings (
    mapping_id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    file_id INTEGER NOT NULL UNIQUE REFERENCES source_files (file_id),
    version_key TEXT REFERENCES document_versions (version_key),
    identity_status TEXT NOT NULL CHECK (identity_status IN ({_values(IdentityStatus)})),
    confirmation TEXT CHECK (confirmation IS NULL OR confirmation IN ('confirmed', 'provisional')),
    doc_id_candidate TEXT,
    doc_id_basis TEXT,
    version_candidate INTEGER CHECK (version_candidate IS NULL OR version_candidate >= 1),
    version_basis TEXT,
    opened_by_event TEXT NOT NULL REFERENCES ingestion_events (event_id),
    closed_by_event TEXT REFERENCES ingestion_events (event_id),
    close_reason TEXT CHECK (close_reason IS NULL OR close_reason IN ({_values(CloseReason)})),
    CHECK ((closed_by_event IS NULL) = (close_reason IS NULL)),
    CHECK ((identity_status IN ('resolved', 'collision')) = (version_key IS NOT NULL)),
    CHECK ((identity_status = 'resolved') = (confirmation IS NOT NULL))
) STRICT;

CREATE UNIQUE INDEX path_mappings_one_open_per_path
    ON path_mappings (path) WHERE closed_by_event IS NULL;

CREATE TABLE identity_issues (
    issue_id INTEGER PRIMARY KEY,
    event_id TEXT NOT NULL REFERENCES ingestion_events (event_id),
    kind TEXT NOT NULL CHECK (kind IN ({_values(IssueKind)})),
    path TEXT NOT NULL,
    version_key TEXT REFERENCES document_versions (version_key),
    file_id INTEGER REFERENCES source_files (file_id),
    detail TEXT NOT NULL,
    evidence_json TEXT NOT NULL
) STRICT;

CREATE TABLE lineage_links (
    from_key TEXT NOT NULL REFERENCES document_versions (version_key),
    relation TEXT NOT NULL CHECK (relation IN ('supersedes')),
    to_key TEXT NOT NULL REFERENCES document_versions (version_key),
    basis TEXT NOT NULL,
    event_id TEXT NOT NULL REFERENCES ingestion_events (event_id),
    PRIMARY KEY (from_key, relation, to_key),
    CHECK (from_key <> to_key)
) STRICT;
"""

APPEND_ONLY: Final = "catalog history is append-only"
_FROZEN_TABLES: Final = (
    "ingestion_events",
    "source_texts",
    "source_files",
    "registry_rows",
    "version_fields",
    "identity_issues",
    "lineage_links",
)
_GUARDS: Final = (
    "".join(
        f"CREATE TRIGGER {table}_no_update BEFORE UPDATE ON {table} "
        f"BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY}'); END;\n"
        for table in _FROZEN_TABLES
    )
    + "".join(
        f"CREATE TRIGGER {table}_no_delete BEFORE DELETE ON {table} "
        f"BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY}'); END;\n"
        for table in (*_FROZEN_TABLES, "document_versions", "path_mappings")
    )
    + f"""
CREATE TRIGGER document_versions_identity_fixed
BEFORE UPDATE OF version_key, doc_id, version, text_id, status, valid_from, document_type,
    authority_tier, classification_basis, first_event_id ON document_versions
BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY}'); END;

CREATE TRIGGER document_versions_only_into_collision
BEFORE UPDATE OF identity_state ON document_versions
WHEN NEW.identity_state <> 'collision'
BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY}'); END;

CREATE TRIGGER path_mappings_identity_fixed
BEFORE UPDATE OF mapping_id, path, file_id, version_key, identity_status, confirmation,
    doc_id_candidate, doc_id_basis, version_candidate, version_basis, opened_by_event
    ON path_mappings
BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY}'); END;

CREATE TRIGGER path_mappings_close_once
BEFORE UPDATE OF closed_by_event, close_reason ON path_mappings
WHEN OLD.closed_by_event IS NOT NULL
BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY}'); END;
"""
)


_RELEASE_TABLES: Final = ("releases", "release_events")
# Added to a staged copy by ``enable_releases``, one statement at a time so that it stays inside
# the caller's transaction.
RELEASE_SCHEMA: Final = (
    """CREATE TABLE releases (
    release INTEGER PRIMARY KEY CHECK (release >= 1),
    name TEXT NOT NULL,
    digest TEXT NOT NULL CHECK (length(digest) = 64)
) STRICT""",
    f"""CREATE TABLE release_events (
    event_id TEXT PRIMARY KEY REFERENCES ingestion_events (event_id),
    release INTEGER NOT NULL REFERENCES releases (release),
    line_number INTEGER NOT NULL CHECK (line_number >= 1),
    action TEXT NOT NULL CHECK (action IN ('UPSERT', 'RETIRE', 'DELETE')),
    version_key TEXT REFERENCES document_versions (version_key),
    path TEXT NOT NULL,
    effective_from TEXT NOT NULL CHECK (effective_from GLOB {DATE_GLOB}),
    event_json TEXT NOT NULL,
    UNIQUE (release, line_number)
) STRICT""",
    *(
        f"CREATE TRIGGER {table}_no_{verb.lower()} BEFORE {verb} ON {table} "
        f"BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY}'); END"
        for table in _RELEASE_TABLES
        for verb in ("UPDATE", "DELETE")
    ),
)


class CatalogError(Exception):
    """The catalog cannot be used or a write would break its rules."""


class CatalogSchemaError(CatalogError):
    """The file is not a catalog of the supported schema version."""


class CatalogIntegrityError(CatalogError):
    """Stored data fails a hash or consistency check."""


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def weakest_eligibility(document: ParsedDocument) -> CitationEligibility:
    present = {block.citation_eligibility for block in document.blocks}
    return next(level for level in ELIGIBILITY_ORDER if level in present)


class VersionCatalog:
    """An open catalog file. Use ``VersionCatalog.open(path)``, ideally as a context manager."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self._in_transaction = False

    # --- Lifecycle --------------------------------------------------------------------------------

    @classmethod
    def open(cls, path: Path) -> Self:
        """Open (or create) a catalog file and check its schema version."""
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, autocommit=True)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            tables = connection.execute(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table'"
            ).fetchone()[0]
            if version == 0 and tables == 0:
                # One script, one transaction: tables, guards and the version appear together.
                connection.executescript(
                    f"BEGIN IMMEDIATE;\n{SCHEMA}\n{_GUARDS}\n"
                    f"PRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;"
                )
            elif version not in (SCHEMA_VERSION, RELEASE_SCHEMA_VERSION):
                raise CatalogSchemaError(
                    f"{path.name} has schema version {version}; this code reads versions "
                    f"{SCHEMA_VERSION} and {RELEASE_SCHEMA_VERSION}"
                )
        except sqlite3.DatabaseError as error:
            connection.close()
            raise CatalogSchemaError(
                f"{path.name} is not a usable SQLite catalog ({type(error).__name__})"
            ) from None
        except BaseException:
            connection.close()
            raise
        return cls(connection)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """All writes inside commit together, or none do."""
        if self._in_transaction:
            raise RuntimeError("catalog transactions do not nest")
        self.connection.execute("BEGIN IMMEDIATE")
        self._in_transaction = True
        try:
            yield
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise
        else:
            self.connection.execute("COMMIT")
        finally:
            self._in_transaction = False

    def _require_transaction(self) -> None:
        if not self._in_transaction:
            raise RuntimeError("catalog writes need an open transaction()")

    def check_integrity(self) -> None:
        """SQLite integrity, foreign keys and every stored text hash; raise when any fails."""
        result = self.connection.execute("PRAGMA integrity_check").fetchall()
        if result != [("ok",)]:
            raise CatalogIntegrityError(f"SQLite integrity check failed: {result[:3]}")
        broken = self.connection.execute("PRAGMA foreign_key_check").fetchall()
        if broken:
            raise CatalogIntegrityError(f"{len(broken)} rows break foreign keys")
        for (text_id,) in self.connection.execute("SELECT text_id FROM source_texts").fetchall():
            self.text_document(text_id)

    # --- Releases (schema 2) ----------------------------------------------------------------------

    def _holds_releases(self) -> bool:
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        return bool(version == RELEASE_SCHEMA_VERSION)

    def enable_releases(self) -> None:
        """Add the release tables to this file; nothing happens when they are already there."""
        self._require_transaction()
        if self._holds_releases():
            return
        for statement in RELEASE_SCHEMA:
            self.connection.execute(statement)
        self.connection.execute(f"PRAGMA user_version = {RELEASE_SCHEMA_VERSION}")

    def add_release(self, release: AppliedRelease) -> None:
        self._require_transaction()
        self.connection.execute(
            "INSERT INTO releases VALUES (?, ?, ?)",
            (release.release, release.name, release.digest),
        )

    def releases(self) -> tuple[AppliedRelease, ...]:
        if not self._holds_releases():
            return ()
        rows = self.connection.execute(
            "SELECT release, name, digest FROM releases ORDER BY release"
        ).fetchall()
        return tuple(AppliedRelease(release=r, name=n, digest=d) for r, n, d in rows)

    def add_release_event(self, event: StoredReleaseEvent) -> None:
        self._require_transaction()
        values = tuple(event.model_dump().values())
        self.connection.execute(
            "INSERT INTO release_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)", values
        )

    def release_events(self) -> tuple[StoredReleaseEvent, ...]:
        """Every applied release line, in release then line order."""
        if not self._holds_releases():
            return ()
        names = tuple(StoredReleaseEvent.model_fields)
        rows = self.connection.execute(
            f"SELECT {', '.join(names)} FROM release_events ORDER BY release, line_number"
        ).fetchall()
        return tuple(
            StoredReleaseEvent.model_validate(dict(zip(names, row, strict=True))) for row in rows
        )

    # --- Writes -----------------------------------------------------------------------------------

    def add_event(self, event: IngestionEvent) -> None:
        self._require_transaction()
        self.connection.execute(
            "INSERT INTO ingestion_events VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                event.kind.value,
                event.source,
                event.input_digest,
                event.plan_digest,
                event.emitted_at,
                event.recorded_at,
            ),
        )

    def add_text(self, document: ParsedDocument) -> int:
        """Store a parsed document's canonical text once; return its ``text_id``."""
        self._require_transaction()
        canonical_sha256 = _sha256_text(document.canonical_text)
        found = self.connection.execute(
            "SELECT text_id, canonical_sha256 FROM source_texts "
            "WHERE source_sha256 = ? AND parser = ? AND parser_version = ?",
            (document.input_sha256, document.parser, document.parser_version),
        ).fetchone()
        if found is not None:
            if found[1] != canonical_sha256:
                raise CatalogIntegrityError(
                    f"text {found[0]}: the same bytes and parser gave different canonical text"
                )
            return int(found[0])
        cursor = self.connection.execute(
            "INSERT INTO source_texts (source_sha256, parser, parser_version, canonical_sha256, "
            "canonical_text, document_json, weakest_eligibility) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                document.input_sha256,
                document.parser,
                document.parser_version,
                canonical_sha256,
                document.canonical_text,
                document.model_dump_json(exclude={"canonical_text"}),
                weakest_eligibility(document).value,
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def add_source_file(self, event_id: str, file: SourceFile, text_id: int | None) -> int:
        self._require_transaction()
        if text_id is not None:
            row = self.connection.execute(
                "SELECT source_sha256 FROM source_texts WHERE text_id = ?", (text_id,)
            ).fetchone()
            if row is None or row[0] != file.source_sha256:
                raise CatalogIntegrityError(
                    f"{file.path}: the text's source SHA-256 does not match the file's bytes"
                )
        cursor = self.connection.execute(
            "INSERT INTO source_files (event_id, path, system, source_format, size_bytes, "
            "source_sha256, inventory_status, parse_status, reason, text_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                file.path,
                file.system,
                file.source_format.value if file.source_format else None,
                file.size_bytes,
                file.source_sha256,
                file.inventory_status.value,
                file.parse_status.value,
                file.reason,
                text_id,
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def add_registry_row(self, event_id: str, row: RowEvidence, file_id: int | None) -> None:
        self._require_transaction()
        self.connection.execute(
            "INSERT INTO registry_rows VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                row.record.row_number,
                row.record.path,
                row.record.model_dump_json(),
                file_id,
                row.result.status.value,
                row.result.model_dump_json(),
            ),
        )

    def register_version(
        self, record: VersionRecord, text_id: int | None, event_id: str
    ) -> RegisterOutcome:
        """Add a version, or report what happened to an existing one; never overwrite it.

        Same key and same text: nothing changes. Same key and other text: the existing version
        keeps its text and metadata but becomes a collision, blocked from retrieval.
        """
        self._require_transaction()
        existing = self.connection.execute(
            "SELECT text_id, identity_state FROM document_versions WHERE version_key = ?",
            (record.key,),
        ).fetchone()
        if existing is None:
            collision = record.identity_state is VersionIdentityState.COLLISION
            if not collision and text_id is None:
                raise CatalogError(f"{record.key}: a version needs canonical text")
            eligibility = (
                RetrievalEligibility.BLOCKED_IDENTITY_COLLISION
                if collision
                else RetrievalEligibility.UNDETERMINED
            )
            classification = record.classification
            self.connection.execute(
                "INSERT INTO document_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.key,
                    record.doc_id,
                    record.version,
                    record.identity_state.value,
                    text_id,
                    record.status,
                    record.valid_from,
                    record.valid_to,
                    record.published_at,
                    classification.document_type,
                    classification.authority_tier.value,
                    classification.basis,
                    eligibility.value,
                    event_id,
                ),
            )
            self.connection.executemany(
                "INSERT INTO version_fields VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        record.key,
                        value.field.value,
                        value.selected_value,
                        value.confirmation.value,
                        _json([e.model_dump() for e in value.evidence]),
                    )
                    for value in record.fields
                ],
            )
            return RegisterOutcome.CREATED
        existing_text, state = existing
        if state == VersionIdentityState.COLLISION.value:
            return RegisterOutcome.COLLISION
        if text_id is not None and existing_text == text_id:
            return RegisterOutcome.ALREADY_PRESENT
        self.connection.execute(
            "UPDATE document_versions SET identity_state = ?, retrieval_eligibility = ? "
            "WHERE version_key = ?",
            (
                VersionIdentityState.COLLISION.value,
                RetrievalEligibility.BLOCKED_IDENTITY_COLLISION.value,
                record.key,
            ),
        )
        return RegisterOutcome.COLLISION

    def map_path(self, file_id: int, identity: MappingIdentity, event_id: str) -> int:
        """Record that ``file_id`` now occupies its path, closing the previous open mapping."""
        self._require_transaction()
        found = self.connection.execute(
            "SELECT path, text_id FROM source_files WHERE file_id = ?", (file_id,)
        ).fetchone()
        if found is None:
            raise CatalogError(f"no source file {file_id}")
        path, text_id = found
        if identity.version_key is not None:
            version = self.connection.execute(
                "SELECT text_id, identity_state FROM document_versions WHERE version_key = ?",
                (identity.version_key,),
            ).fetchone()
            if version is None:
                raise CatalogError(f"{path}: version {identity.version_key} is not registered")
            in_collision = version[1] == VersionIdentityState.COLLISION.value
            if identity.status is IdentityStatus.RESOLVED and (
                in_collision or version[0] != text_id
            ):
                raise CatalogIntegrityError(
                    f"{path}: a resolved mapping needs the version's own text, outside collision"
                )
            if identity.status is IdentityStatus.COLLISION and not in_collision:
                raise CatalogIntegrityError(f"{path}: {identity.version_key} is not in collision")
        current = self.connection.execute(
            "SELECT mapping_id, file_id FROM path_mappings "
            "WHERE path = ? AND closed_by_event IS NULL",
            (path,),
        ).fetchone()
        if current is not None and current[1] == file_id:
            return int(current[0])
        if current is not None:
            self.connection.execute(
                "UPDATE path_mappings SET closed_by_event = ?, close_reason = ? "
                "WHERE mapping_id = ?",
                (event_id, CloseReason.REPLACED_AT_PATH.value, current[0]),
            )
        cursor = self.connection.execute(
            "INSERT INTO path_mappings (path, file_id, version_key, identity_status, "
            "confirmation, doc_id_candidate, doc_id_basis, version_candidate, version_basis, "
            "opened_by_event) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                path,
                file_id,
                identity.version_key,
                identity.status.value,
                identity.confirmation.value if identity.confirmation else None,
                identity.doc_id_candidate,
                identity.doc_id_basis,
                identity.version_candidate,
                identity.version_basis,
                event_id,
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def remove_path(self, path: str, event_id: str) -> None:
        """Close the open mapping at ``path`` because a release removed what was there."""
        self._require_transaction()
        cursor = self.connection.execute(
            "UPDATE path_mappings SET closed_by_event = ?, close_reason = ? "
            "WHERE path = ? AND closed_by_event IS NULL",
            (event_id, CloseReason.REMOVED_FROM_PATH.value, path),
        )
        if cursor.rowcount != 1:
            raise CatalogError(f"{path}: no open mapping to remove")

    def record_issue(self, event_id: str, issue: Issue, file_id: int | None) -> int:
        self._require_transaction()
        cursor = self.connection.execute(
            "INSERT INTO identity_issues (event_id, kind, path, version_key, file_id, detail, "
            "evidence_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                issue.kind.value,
                issue.path,
                issue.version_key,
                file_id,
                issue.detail,
                _json(issue.evidence),
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def record_lineage(self, link: LineageLink) -> None:
        self._require_transaction()
        self.connection.execute(
            "INSERT INTO lineage_links VALUES (?, ?, ?, ?, ?)",
            (link.from_key, link.relation, link.to_key, link.basis, link.event_id),
        )

    # --- Reads ------------------------------------------------------------------------------------

    def event(self, event_id: str) -> IngestionEvent | None:
        row = self.connection.execute(
            "SELECT * FROM ingestion_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        return self._event(row) if row else None

    def events(self) -> tuple[IngestionEvent, ...]:
        rows = self.connection.execute("SELECT * FROM ingestion_events ORDER BY rowid")
        return tuple(self._event(row) for row in rows.fetchall())

    @staticmethod
    def _event(row: tuple[Any, ...]) -> IngestionEvent:
        keys = ("event_id", "kind", "source", "input_digest", "plan_digest", "emitted_at")
        return IngestionEvent.model_validate(dict(zip((*keys, "recorded_at"), row, strict=True)))

    def text_document(self, text_id: int | None) -> ParsedDocument:
        """The stored parsed document, after checking its canonical text against its hash."""
        row = self.connection.execute(
            "SELECT source_sha256, canonical_sha256, canonical_text, document_json "
            "FROM source_texts WHERE text_id = ?",
            (text_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"no source text {text_id}")
        source_sha256, canonical_sha256, canonical_text, document_json = row
        if _sha256_text(canonical_text) != canonical_sha256:
            raise CatalogIntegrityError(f"text {text_id}: canonical text hash mismatch")
        document = ParsedDocument.model_validate(
            {**json.loads(document_json), "canonical_text": canonical_text}
        )
        if document.input_sha256 != source_sha256:
            raise CatalogIntegrityError(f"text {text_id}: source SHA-256 mismatch")
        return document

    def weakest_eligibility(self, text_id: int) -> CitationEligibility:
        row = self.connection.execute(
            "SELECT weakest_eligibility FROM source_texts WHERE text_id = ?", (text_id,)
        ).fetchone()
        if row is None:
            raise LookupError(f"no source text {text_id}")
        return CitationEligibility(row[0])

    def version(self, key: str) -> StoredVersion | None:
        found = self.connection.execute(
            "SELECT doc_id, version, identity_state, text_id, valid_to, published_at, "
            "document_type, authority_tier, classification_basis, retrieval_eligibility, "
            "first_event_id FROM document_versions WHERE version_key = ?",
            (key,),
        ).fetchone()
        if found is None:
            return None
        (doc_id, number, state, text_id, valid_to, published, doc_type, tier, basis) = found[:9]
        record = VersionRecord(
            doc_id=doc_id,
            version=number,
            identity_state=VersionIdentityState(state),
            classification=Classification(
                document_type=doc_type, authority_tier=AuthorityTier(tier), basis=basis
            ),
            fields=self.fields(key),
            valid_to=valid_to,
            published_at=published,
        )
        return StoredVersion(
            record=record,
            retrieval_eligibility=RetrievalEligibility(found[9]),
            text_id=text_id,
            first_event_id=found[10],
        )

    def versions(self, doc_id: str | None = None) -> tuple[StoredVersion, ...]:
        query = "SELECT version_key FROM document_versions"
        params: tuple[str, ...] = ()
        if doc_id is not None:
            query += " WHERE doc_id = ?"
            params = (doc_id,)
        keys = self.connection.execute(query + " ORDER BY doc_id, version", params).fetchall()
        return tuple(v for (key,) in keys if (v := self.version(key)) is not None)

    def fields(self, key: str) -> tuple[FieldValue, ...]:
        rows = self.connection.execute(
            "SELECT field, selected_value, confirmation, evidence_json FROM version_fields "
            "WHERE version_key = ?",
            (key,),
        ).fetchall()
        values = {
            CatalogField(field): FieldValue(
                field=CatalogField(field),
                selected_value=selected,
                confirmation=Confirmation(confirmation),
                evidence=tuple(FieldEvidence.model_validate(e) for e in json.loads(evidence)),
            )
            for field, selected, confirmation, evidence in rows
        }
        return tuple(values[field] for field in CatalogField if field in values)

    def document(self, key: str) -> ParsedDocument:
        """The canonical document of a version; refused for versions in collision."""
        version = self.version(key)
        if version is None:
            raise LookupError(f"no version {key}")
        if version.text_id is None:
            raise LookupError(f"{key} is an identity collision and has no canonical text")
        return self.text_document(version.text_id)

    _MAPPING_COLUMNS: Final = (
        "m.mapping_id, m.path, m.file_id, f.text_id, m.version_key, m.identity_status, "
        "m.confirmation, m.doc_id_candidate, m.doc_id_basis, m.version_candidate, "
        "m.version_basis, m.opened_by_event, m.closed_by_event, m.close_reason"
    )

    def _mappings(self, where: str, params: tuple[Any, ...]) -> tuple[PathMapping, ...]:
        rows = self.connection.execute(
            f"SELECT {self._MAPPING_COLUMNS} FROM path_mappings m "
            f"JOIN source_files f ON f.file_id = m.file_id WHERE {where} ORDER BY m.mapping_id",
            params,
        ).fetchall()
        names = [part.strip().split(".")[1] for part in self._MAPPING_COLUMNS.split(",")]
        return tuple(PathMapping.model_validate(dict(zip(names, row, strict=True))) for row in rows)

    def path_history(self, path: str) -> tuple[PathMapping, ...]:
        return self._mappings("m.path = ?", (path,))

    def current_mapping(self, path: str) -> PathMapping | None:
        found = self._mappings("m.path = ? AND m.closed_by_event IS NULL", (path,))
        return found[0] if found else None

    def mappings_for(self, key: str) -> tuple[PathMapping, ...]:
        return self._mappings("m.version_key = ?", (key,))

    def mappings(self) -> tuple[PathMapping, ...]:
        return self._mappings("1 = 1", ())

    def issues(self, kind: IssueKind | None = None) -> tuple[StoredIssue, ...]:
        query = (
            "SELECT issue_id, event_id, file_id, kind, path, version_key, detail, evidence_json "
            "FROM identity_issues"
        )
        params: tuple[str, ...] = ()
        if kind is not None:
            query += " WHERE kind = ?"
            params = (kind.value,)
        rows = self.connection.execute(query + " ORDER BY issue_id", params).fetchall()
        return tuple(
            StoredIssue(
                issue_id=issue_id,
                event_id=event_id,
                file_id=file_id,
                issue=Issue(
                    kind=IssueKind(kind_value),
                    path=path,
                    version_key=key,
                    detail=detail,
                    evidence=json.loads(evidence),
                ),
            )
            for issue_id, event_id, file_id, kind_value, path, key, detail, evidence in rows
        )

    def lineage(self, key: str) -> tuple[LineageLink, ...]:
        rows = self.connection.execute(
            "SELECT from_key, relation, to_key, basis, event_id FROM lineage_links "
            "WHERE from_key = ? ORDER BY rowid",
            (key,),
        ).fetchall()
        names = ("from_key", "relation", "to_key", "basis", "event_id")
        return tuple(LineageLink.model_validate(dict(zip(names, r, strict=True))) for r in rows)

    def source_files(self) -> tuple[StoredSourceFile, ...]:
        rows = self.connection.execute(
            "SELECT f.file_id, f.event_id, f.path, f.system, f.source_format, f.size_bytes, "
            "f.source_sha256, f.inventory_status, f.parse_status, f.reason, f.text_id, t.parser "
            "FROM source_files f LEFT JOIN source_texts t ON t.text_id = f.text_id "
            "ORDER BY f.file_id"
        ).fetchall()
        names = (
            "path",
            "system",
            "source_format",
            "size_bytes",
            "source_sha256",
            "inventory_status",
            "parse_status",
            "reason",
        )
        return tuple(
            StoredSourceFile(
                file_id=row[0],
                event_id=row[1],
                file=SourceFile.model_validate(dict(zip(names, row[2:10], strict=True))),
                text_id=row[10],
                parser=row[11],
            )
            for row in rows
        )

    def registry_rows(self) -> tuple[StoredRegistryRow, ...]:
        rows = self.connection.execute(
            "SELECT event_id, row_number, record_json, file_id, reconciliation_json "
            "FROM registry_rows ORDER BY row_number, event_id"
        ).fetchall()
        return tuple(
            StoredRegistryRow(
                event_id=event_id,
                row_number=row_number,
                record=RegistryRecord.model_validate_json(record_json),
                file_id=file_id,
                result=RegistryRowResult.model_validate_json(result_json),
            )
            for event_id, row_number, record_json, file_id, result_json in rows
        )
