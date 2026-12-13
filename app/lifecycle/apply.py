"""Apply one change release to a staged copy of the previous state, then publish it whole.

A *state* is a folder ``release_N`` under the state root holding ``state.sqlite`` (the catalog),
``report.json`` and, when indexing was asked for, ``index``. Release 1 starts from the baseline
catalog (and ``baseline/index``), release N from state N-1; neither is ever written to.

Everything a release does happens in a staging folder, and one rename publishes it, so readers see
the old state or the complete new one and never a part. A failed or killed run leaves only a
staging folder, which the next run discards. Running a published release again changes nothing;
other content under the same release number is refused. ``journal.jsonl`` records every attempt.
Runs for one state root are not meant to overlap.
"""

import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.ingestion.catalog_build import VersionClass, classify_version, select_versions
from app.ingestion.identity import classify
from app.ingestion.inventory import FileStatus
from app.ingestion.metadata import DocumentMetadata, MetadataField, extract_metadata
from app.ingestion.models import ParsedDocument
from app.ingestion.parsers import parse_document
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.sample_indexing import JournalEvent, append_journal, repair_journal
from app.lifecycle.release_index import IndexOpener
from app.lifecycle.releases import (
    Release,
    ReleaseAction,
    ReleaseEvent,
    load_release,
    source_format,
)
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import (
    AppliedRelease,
    CatalogField,
    CloseReason,
    Confirmation,
    EventKind,
    FieldValue,
    IdentityStatus,
    IngestionEvent,
    LineageLink,
    MappingIdentity,
    ParseStatus,
    SourceFile,
    StoredReleaseEvent,
    VersionIdentityState,
    VersionRecord,
)

STATE_FILE: Final = "state.sqlite"
REPORT_FILE: Final = "report.json"
JOURNAL_FILE: Final = "journal.jsonl"
INDEX_DIR: Final = "index"
BASELINE_DIR: Final = "baseline"
BASELINE_FILE: Final = "baseline.json"
_INDEXABLE: Final = (VersionClass.INDEXABLE_CONFIRMED, VersionClass.INDEXABLE_PROVISIONAL)


class ApplyError(Exception):
    """The release cannot be applied to this state; nothing was published."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EventResult(_Frozen):
    event_id: str
    action: str
    version_key: str | None
    path: str
    effective_from: str
    outcome: str  # applied | already_present | duplicate_event
    notes: tuple[str, ...] = ()


class IndexSummary(_Frozen):
    identity: str
    added: tuple[str, ...]  # version keys indexed by this run, in event order
    removed: tuple[str, ...]  # version keys purged by this run
    versions: int  # versions the index holds afterwards


class ApplyResult(_Frozen):
    release: int
    name: str
    outcome: str  # applied | unchanged
    checkpoint: str
    state_dir: str
    digest: str
    events: tuple[EventResult, ...]
    index: IndexSummary | None = None


def state_dir(state_root: Path, release: int) -> Path:
    return state_root / f"release_{release}"


async def apply_release(
    release_dir: Path,
    *,
    state_root: Path,
    baseline_catalog: Path,
    index: IndexOpener | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> ApplyResult:
    """Apply the release in ``release_dir`` and publish ``state_root/release_N``.

    With ``index``, the previous state's index is copied and brought up to date in the same
    publication. A state either continues the previous index or neither has one.
    """
    release = load_release(release_dir)
    baseline = _baseline_digests(baseline_catalog)
    previous_dir = state_dir(state_root, release.number - 1)
    previous = baseline_catalog if release.number == 1 else previous_dir / STATE_FILE
    if not previous.is_file():
        raise ApplyError(f"release {release.number - 1} has not been applied in {state_root.name}")
    target = state_dir(state_root, release.number)
    run_id = uuid.uuid4().hex

    def journal(event: str, **detail: str) -> None:
        path = state_root / JOURNAL_FILE
        repair_journal(path)
        append_journal(path, JournalEvent(run_id, release.name, event, now().isoformat(), detail))

    if target.exists():
        result = _replay(target, release, previous, baseline, indexed=index is not None)
        journal("skipped")
        return result

    previous_index = (
        state_root / BASELINE_DIR if release.number == 1 else previous_dir
    ) / INDEX_DIR
    if index is None and previous_index.is_dir():
        raise ApplyError("the previous state has an index; apply this release with indexing")
    if index is not None and not previous_index.is_dir():
        raise ApplyError(
            "there is no index to continue: build the baseline index first"
            if release.number == 1
            else f"release {release.number - 1} was applied with no index"
        )

    for leftover in state_root.glob(f".staging-release_{release.number}-*"):
        shutil.rmtree(leftover)
    staging = state_root / f".staging-release_{release.number}-{run_id[:8]}"
    staging.mkdir(parents=True)
    journal("started")
    try:
        _copy_catalog(previous, staging / STATE_FILE)
        with VersionCatalog.open(staging / STATE_FILE) as catalog:
            _check_base(catalog, release, baseline)
            with catalog.transaction():
                events = _apply_events(catalog, release, recorded_at=now().isoformat())
            catalog.check_integrity()
            additions, stale = _index_changes(catalog, events)
        summary = None
        if index is not None:
            shutil.copytree(previous_index, staging / INDEX_DIR)
            summary = await _update_index(staging / INDEX_DIR, index, additions, stale)
        result = ApplyResult(
            release=release.number,
            name=release.name,
            outcome="applied",
            checkpoint=f"release_{release.number}",
            state_dir=target.as_posix(),
            digest=release.digest,
            events=events,
            index=summary,
        )
        _write_report(staging, result)
        _publish(staging, target)
    except BaseException as error:
        shutil.rmtree(staging, ignore_errors=True)
        journal("failed", error_class=type(error).__name__, message=str(error))
        raise
    journal("processed")
    return result


async def build_baseline_index(
    *, state_root: Path, baseline_catalog: Path, index: IndexOpener
) -> IndexSummary:
    """Index every indexable baseline version into ``state_root/baseline/index``, once."""
    digests = list(_baseline_digests(baseline_catalog))
    target = state_root / BASELINE_DIR
    if target.exists():
        held = json.loads((target / BASELINE_FILE).read_text(encoding="utf-8"))
        if held["digests"] != digests:
            raise ApplyError("the baseline index was built from a different baseline")
        return IndexSummary.model_validate({**held["index"], "added": (), "removed": ()})

    for leftover in state_root.glob(".staging-baseline-*"):
        shutil.rmtree(leftover)
    staging = state_root / f".staging-baseline-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True)
    try:
        copy = staging / STATE_FILE
        _copy_catalog(baseline_catalog, copy)
        keys = select_versions(copy, include_provisional=True)
        with VersionCatalog.open(copy) as catalog:
            additions = {key: catalog.document(key) for key in keys}
        copy.unlink()
        summary = await _update_index(staging / INDEX_DIR, index, additions, ())
        (staging / BASELINE_FILE).write_text(
            json.dumps({"digests": digests, "index": summary.model_dump(mode="json")}, indent=2),
            encoding="utf-8",
        )
        _publish(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def _write_report(directory: Path, result: ApplyResult) -> None:
    (directory / REPORT_FILE).write_text(result.model_dump_json(indent=2), encoding="utf-8")


def _publish(staging: Path, target: Path) -> None:
    """The single step that makes a state visible."""
    os.rename(staging, target)


def _replay(
    target: Path,
    release: Release,
    previous: Path,
    baseline: tuple[str, str],
    *,
    indexed: bool,
) -> ApplyResult:
    """The published result of a release that is already applied; nothing is written."""
    with VersionCatalog.open(target / STATE_FILE) as catalog:
        history = catalog.releases()
        held = [
            (e.input_digest, e.plan_digest)
            for e in catalog.events()
            if e.kind is EventKind.BASELINE_SNAPSHOT
        ]
    if len(history) != release.number or history[-1].digest != release.digest:
        raise ApplyError(f"{target.name} was already applied with different content")
    earlier: tuple[AppliedRelease, ...] = ()
    if release.number > 1:
        with VersionCatalog.open(previous) as catalog:
            earlier = catalog.releases()
    if held != [baseline] or history[:-1] != earlier:
        raise ApplyError(f"{target.name} was built on a different history")
    if indexed and not (target / INDEX_DIR).is_dir():
        raise ApplyError(f"{target.name} was published with no index")
    report = target / REPORT_FILE
    if not report.is_file():
        raise ApplyError(f"{target.name} has no {REPORT_FILE}")
    result = ApplyResult.model_validate_json(report.read_text(encoding="utf-8"))
    return result.model_copy(update={"outcome": "unchanged"})


# --- The index ------------------------------------------------------------------------------------


def _index_changes(
    catalog: VersionCatalog, events: tuple[EventResult, ...]
) -> tuple[dict[str, ParsedDocument], tuple[str, ...]]:
    """What the index must hold (delivered versions) and lose (versions with no copy left)."""
    stale: list[str] = []
    for result in events:
        key = result.version_key
        if result.action != ReleaseAction.DELETE.value or key is None or key in stale:
            continue
        stored = catalog.version(key)
        assert stored is not None
        if not any(
            m.close_reason is not CloseReason.REMOVED_FROM_PATH and m.text_id == stored.text_id
            for m in catalog.mappings_for(key)
        ):
            stale.append(key)
    additions: dict[str, ParsedDocument] = {}
    for result in events:
        key = result.version_key
        # A repeat delivery counts too: its version may have been purged by an earlier DELETE.
        if result.action != ReleaseAction.UPSERT.value or result.outcome == "duplicate_event":
            continue
        assert key is not None
        stored = catalog.version(key)
        assert stored is not None
        document = catalog.document(key)
        if key not in stale and classify_version(stored.record.identity_state, document) in (
            _INDEXABLE
        ):
            additions[key] = document
    return additions, tuple(stale)


async def _update_index(
    directory: Path,
    opener: IndexOpener,
    additions: dict[str, ParsedDocument],
    stale: tuple[str, ...],
) -> IndexSummary:
    async with opener(directory) as index:
        removed = [key for key in stale if await index.remove(key)]
        held = set(index.versions())
        for key, document in additions.items():
            await index.add(key, document)  # an unchanged, indexed version costs nothing
        return IndexSummary(
            identity=index.identity,
            added=tuple(key for key in additions if key not in held),
            removed=tuple(removed),
            versions=len(index.versions()),
        )


# --- The previous state ---------------------------------------------------------------------------


def _baseline_digests(catalog_path: Path) -> tuple[str, str]:
    if not catalog_path.is_file():
        raise ApplyError(f"the baseline catalog {catalog_path.name} does not exist")
    connection = sqlite3.connect(f"{catalog_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT input_digest, plan_digest FROM ingestion_events WHERE kind = ?",
            (EventKind.BASELINE_SNAPSHOT.value,),
        ).fetchall()
    except sqlite3.DatabaseError as error:
        raise ApplyError(f"the baseline catalog is unreadable ({type(error).__name__})") from None
    finally:
        connection.close()
    if len(rows) != 1:
        raise ApplyError("the baseline catalog does not hold exactly one baseline")
    return rows[0][0], rows[0][1]


def _copy_catalog(source: Path, target: Path) -> None:
    """A consistent copy that only reads the source."""
    reader = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
    writer = sqlite3.connect(target)
    try:
        reader.backup(writer)
    finally:
        reader.close()
        writer.close()


def _check_base(catalog: VersionCatalog, release: Release, baseline: tuple[str, str]) -> None:
    held = [
        (e.input_digest, e.plan_digest)
        for e in catalog.events()
        if e.kind is EventKind.BASELINE_SNAPSHOT
    ]
    if held != [baseline]:
        raise ApplyError("the previous state was built from a different baseline")
    if [r.release for r in catalog.releases()] != list(range(1, release.number)):
        raise ApplyError(f"the previous state does not hold releases 1 to {release.number - 1}")


# --- Events ---------------------------------------------------------------------------------------


def _apply_events(
    catalog: VersionCatalog, release: Release, *, recorded_at: str
) -> tuple[EventResult, ...]:
    catalog.enable_releases()
    catalog.add_release(
        AppliedRelease(release=release.number, name=release.name, digest=release.digest)
    )
    results = []
    key: str | None
    for line, event in enumerate(release.events, start=1):
        duplicate = _duplicate(catalog, event)
        if duplicate is not None:
            results.append(duplicate)
            continue
        if event.action is ReleaseAction.UPSERT:
            key, outcome, notes = _upsert(catalog, release, event, recorded_at)
        elif event.action is ReleaseAction.RETIRE:
            key, outcome, notes = _retire(catalog, release, event, recorded_at)
        else:
            key, outcome, notes = _delete(catalog, release, event, recorded_at)
        catalog.add_release_event(
            StoredReleaseEvent(
                event_id=event.event_id,
                release=release.number,
                line_number=line,
                action=event.action.value,
                version_key=key,
                path=event.target_path,
                effective_from=event.effective_from.isoformat(),
                event_json=event.model_dump_json(),
            )
        )
        results.append(
            EventResult(
                event_id=event.event_id,
                action=event.action.value,
                version_key=key,
                path=event.target_path,
                effective_from=event.effective_from.isoformat(),
                outcome=outcome,
                notes=notes,
            )
        )
    return tuple(results)


def _event_digest(event: ReleaseEvent) -> str:
    return hashlib.sha256(event.model_dump_json().encode("utf-8")).hexdigest()


def _duplicate(catalog: VersionCatalog, event: ReleaseEvent) -> EventResult | None:
    """The result of an event that was applied before, or ``None`` when it is new."""
    held = catalog.event(event.event_id)
    if held is None:
        return None
    if held.input_digest != _event_digest(event):
        raise ApplyError(f"{event.event_id}: this event_id was already used for another change")
    applied = next(e for e in catalog.release_events() if e.event_id == event.event_id)
    return EventResult(
        event_id=event.event_id,
        action=event.action.value,
        version_key=applied.version_key,
        path=applied.path,
        effective_from=applied.effective_from,
        outcome="duplicate_event",
        notes=(f"already applied by release {applied.release}",),
    )


def _record_event(
    catalog: VersionCatalog, release: Release, event: ReleaseEvent, recorded_at: str
) -> None:
    catalog.add_event(
        IngestionEvent(
            event_id=event.event_id,
            kind=EventKind.RELEASE_EVENT,
            source=release.name,
            input_digest=_event_digest(event),
            plan_digest=release.digest,
            emitted_at=event.emitted_at,
            recorded_at=recorded_at,
        )
    )


def _upsert(
    catalog: VersionCatalog, release: Release, event: ReleaseEvent, recorded_at: str
) -> tuple[str, str, tuple[str, ...]]:
    assert event.doc_id is not None and event.version is not None and event.version_key is not None
    key, data = event.version_key, release.payloads[event.event_id]
    try:
        document = parse_document(source_format(event.target_path), data)
    except DocumentParseError as error:
        raise ApplyError(f"{event.event_id}: the file cannot be parsed ({error})") from None
    metadata = extract_metadata(document)
    identity = _identity(event, metadata)

    occupant = catalog.current_mapping(event.target_path)
    if occupant is not None and (occupant.version_key or "").partition("@")[0] != event.doc_id:
        raise ApplyError(
            f"{event.event_id}: {event.target_path} holds {occupant.version_key}, "
            f"not a version of {event.doc_id}"
        )
    if event.supersedes is not None and catalog.version(event.supersedes.key) is None:
        raise ApplyError(
            f"{event.event_id}: supersedes {event.supersedes.key}, which is not in the catalog"
        )
    existing = catalog.version(key)
    if any(
        e.action == ReleaseAction.DELETE.value
        and ReleaseEvent.model_validate_json(e.event_json).version_key == key
        for e in catalog.release_events()
    ):
        raise ApplyError(f"{event.event_id}: {key} was deleted and cannot be delivered again")
    new_supersession = event.supersedes is not None and event.supersedes.key not in {
        link.to_key for link in catalog.lineage(key)
    }

    _record_event(catalog, release, event, recorded_at)
    text_id = catalog.add_text(document)
    if existing is not None and (
        existing.text_id != text_id
        or existing.record.valid_from != event.effective_from.isoformat()
        or new_supersession
    ):
        raise ApplyError(
            f"{event.event_id}: {key} already exists with other content, date or supersession"
        )
    file_id = catalog.add_source_file(event.event_id, _source_file(event, data), text_id)
    record, notes = _version_record(event, document, metadata, identity)
    if existing is None:
        catalog.register_version(record, text_id, event.event_id)
    catalog.map_path(
        file_id,
        MappingIdentity(
            status=IdentityStatus.RESOLVED,
            version_key=key,
            confirmation=(
                Confirmation.CONFIRMED
                if identity is VersionIdentityState.CONFIRMED
                else Confirmation.PROVISIONAL
            ),
            doc_id_candidate=event.doc_id,
            doc_id_basis="release_event",
            version_candidate=event.version,
            version_basis="release_event",
        ),
        event.event_id,
    )
    if existing is not None:
        return key, "already_present", notes
    if event.supersedes is not None:
        catalog.record_lineage(
            LineageLink(
                from_key=key,
                relation="supersedes",
                to_key=event.supersedes.key,
                basis="release event supersedes field",
                event_id=event.event_id,
            )
        )
    return key, "applied", notes


def _retire(
    catalog: VersionCatalog, release: Release, event: ReleaseEvent, recorded_at: str
) -> tuple[str, str, tuple[str, ...]]:
    key = event.version_key
    assert key is not None
    occupant = catalog.current_mapping(event.target_path)
    if occupant is None or occupant.version_key != key:
        raise ApplyError(f"{event.event_id}: {event.target_path} does not hold {key}")
    _record_event(catalog, release, event, recorded_at)
    return key, "applied", ("history is kept: the text and the file stay in the catalog",)


def _delete(
    catalog: VersionCatalog, release: Release, event: ReleaseEvent, recorded_at: str
) -> tuple[str | None, str, tuple[str, ...]]:
    """Remove what is at the path; an event that names a version removes all of that version."""
    emitted = datetime.fromisoformat(event.emitted_at).date()
    if event.effective_from > emitted:
        raise ApplyError(f"{event.event_id}: a future-dated DELETE is not supported")
    occupant = catalog.current_mapping(event.target_path)
    if occupant is None:
        raise ApplyError(f"{event.event_id}: {event.target_path} holds nothing to delete")
    named, key = event.version_key, occupant.version_key
    if named is not None and named != key:
        raise ApplyError(f"{event.event_id}: {event.target_path} does not hold {named}")

    _record_event(catalog, release, event, recorded_at)
    if named is None:
        paths = [event.target_path]
    else:
        paths = [m.path for m in catalog.mappings_for(named) if m.closed_by_event is None]
    for path in paths:
        catalog.remove_path(path, event.event_id)
    if key is None:
        return None, "applied", ("the file had no version identity",)
    left = sum(m.closed_by_event is None for m in catalog.mappings_for(key))
    notes = [f"{len(paths)} location(s) removed, {left} left for {key}"]
    stored = catalog.version(key)
    assert stored is not None
    if left and stored.record.identity_state is VersionIdentityState.COLLISION:
        notes.append(f"{key} stays blocked: its identity collision is not reassessed")
    return key, "applied", tuple(notes)


def _stated(metadata: DocumentMetadata, field: MetadataField) -> set[str]:
    return {c.normalized_value for c in metadata.for_field(field) if c.normalized_value is not None}


def _identity(event: ReleaseEvent, metadata: DocumentMetadata) -> VersionIdentityState:
    """Confirmed when the document states the event's identity; refused when it states another."""
    confirmed = True
    for field, expected in (
        (MetadataField.DOC_ID, event.doc_id),
        (MetadataField.VERSION, str(event.version)),
    ):
        found = _stated(metadata, field)
        if found - {expected}:
            raise ApplyError(
                f"{event.event_id}: the document states {field.value} "
                f"{', '.join(sorted(found))}, the event {expected}"
            )
        confirmed = confirmed and bool(found)
    return VersionIdentityState.CONFIRMED if confirmed else VersionIdentityState.PROVISIONAL


def _value(field: CatalogField, value: str | None, confirmed: bool = False) -> FieldValue:
    if value is None:
        confirmation = Confirmation.UNKNOWN
    else:
        confirmation = Confirmation.CONFIRMED if confirmed else Confirmation.PROVISIONAL
    return FieldValue(field=field, selected_value=value, confirmation=confirmation, evidence=())


def _single(values: set[str]) -> str | None:
    return next(iter(values)) if len(values) == 1 else None


def _version_record(
    event: ReleaseEvent,
    document: ParsedDocument,
    metadata: DocumentMetadata,
    identity: VersionIdentityState,
) -> tuple[VersionRecord, tuple[str, ...]]:
    assert event.doc_id is not None and event.version is not None
    effective = event.effective_from.isoformat()
    stated = _stated(metadata, MetadataField.EFFECTIVE_DATE)
    notes = tuple(
        f"the document states effective date {other}; the version is in force from the event "
        f"date {effective}"
        for other in sorted(stated - {effective})
    )
    record = VersionRecord(
        doc_id=event.doc_id,
        version=event.version,
        identity_state=identity,
        classification=classify(event.doc_id),
        fields=(
            _value(CatalogField.TITLE, event.title),
            _value(CatalogField.STATUS, _single(_stated(metadata, MetadataField.STATUS))),
            _value(CatalogField.EFFECTIVE_DATE, effective, confirmed=stated == {effective}),
            _value(CatalogField.OWNER, _single(_stated(metadata, MetadataField.OWNER))),
            _value(CatalogField.SOURCE_SYSTEM, event.source_system),
        ),
    )
    return record, notes


def _source_file(event: ReleaseEvent, data: bytes) -> SourceFile:
    system, separator, _ = event.target_path.partition("/")
    return SourceFile(
        path=event.target_path,
        system=system if separator else None,
        source_format=source_format(event.target_path),
        size_bytes=len(data),
        source_sha256=event.sha256,
        inventory_status=FileStatus.STRUCTURALLY_VALID,
        parse_status=ParseStatus.PARSED,
        reason=None,
    )
