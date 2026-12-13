"""The lifecycle facts of a release state: baseline evidence plus what each release event said.

Every release fact is learned at its release's checkpoint, so a question asked at an earlier
checkpoint never sees it. A version's validity starts at the event's ``effective_from``, which may
be later than the release itself. Baseline facts are derived only for the document families the
releases touch; other families have no facts and stay ineligible.
"""

from app.lifecycle.baseline import derive_family_facts, read_family_inventory
from app.lifecycle.facts import (
    BASELINE,
    Checkpoint,
    EndCause,
    IdentityAssessed,
    LifecycleFact,
    OpenEnd,
    SourceAttached,
    SourceRemoved,
    ValidityEnd,
    ValidityStart,
    VersionDeleted,
    VersionRecorded,
)
from app.lifecycle.releases import ReleaseAction, ReleaseEvent
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import EventKind, StoredReleaseEvent


def state_checkpoint(catalog: VersionCatalog) -> Checkpoint:
    """How much history a catalog holds: the baseline, or the last applied release."""
    releases = catalog.releases()
    return Checkpoint.after_release(releases[-1].release) if releases else BASELINE


def state_facts(catalog: VersionCatalog) -> tuple[LifecycleFact, ...]:
    """Every fact a release state holds, for every checkpoint up to its own."""
    applied = [
        (row, ReleaseEvent.model_validate_json(row.event_json)) for row in catalog.release_events()
    ]
    touched: set[str] = set()
    for row, event in applied:
        if row.version_key is not None:
            touched.add(row.version_key.partition("@")[0])
        if event.supersedes is not None:
            touched.add(event.supersedes.doc_id)
    baseline = {e.event_id for e in catalog.events() if e.kind is EventKind.BASELINE_SNAPSHOT}

    facts: list[LifecycleFact] = []
    for doc_id in sorted(touched):
        if any(v.first_event_id in baseline for v in catalog.versions(doc_id)):
            facts.extend(derive_family_facts(read_family_inventory(catalog, doc_id)).facts)
    for row, event in applied:
        facts.extend(_event_facts(catalog, row, event))
    return tuple(facts)


def _event_facts(
    catalog: VersionCatalog, row: StoredReleaseEvent, event: ReleaseEvent
) -> list[LifecycleFact]:
    key = row.version_key
    if key is None:
        return []
    known_at = Checkpoint.after_release(row.release)
    basis = f"release {row.release} event {row.event_id}"
    facts: list[LifecycleFact] = []
    if event.action is ReleaseAction.UPSERT:
        stored = catalog.version(key)
        assert stored is not None  # the event's foreign key
        if stored.first_event_id == row.event_id:  # this event created the version
            facts += [
                VersionRecorded(
                    fact_id=f"recorded:{row.event_id}",
                    known_at=known_at,
                    basis=basis,
                    doc_id=stored.record.doc_id,
                    version=stored.record.version,
                ),
                IdentityAssessed(
                    fact_id=f"identity:{row.event_id}",
                    known_at=known_at,
                    basis=basis,
                    version_key=key,
                    state=stored.record.identity_state,
                ),
                ValidityStart(
                    fact_id=f"start:{row.event_id}",
                    known_at=known_at,
                    basis=basis,
                    version_key=key,
                    valid_from=event.effective_from,
                ),
                OpenEnd(
                    fact_id=f"open:{row.event_id}",
                    known_at=known_at,
                    basis=basis,
                    version_key=key,
                ),
            ]
            if event.supersedes is not None:
                facts.append(
                    ValidityEnd(
                        fact_id=f"superseded:{row.event_id}",
                        known_at=known_at,
                        basis=basis,
                        version_key=event.supersedes.key,
                        cause=EndCause.SUPERSEDED,
                        ends_on=event.effective_from,
                        successor_key=key,
                    )
                )
        facts.append(
            SourceAttached(
                fact_id=f"source:{row.event_id}",
                known_at=known_at,
                basis=basis,
                version_key=key,
                source_id=row.path,
            )
        )
    elif event.action is ReleaseAction.RETIRE:
        facts.append(
            ValidityEnd(
                fact_id=f"retired:{row.event_id}",
                known_at=known_at,
                basis=basis,
                version_key=key,
                cause=EndCause.RETIRED,
                ends_on=event.effective_from,
            )
        )
    elif event.version_key is not None:  # a DELETE that names the version: all of it goes
        facts.append(
            VersionDeleted(
                fact_id=f"deleted:{row.event_id}",
                known_at=known_at,
                basis=basis,
                version_key=key,
            )
        )
    else:  # a DELETE of one path: only that copy goes
        facts.append(
            SourceRemoved(
                fact_id=f"removed:{row.event_id}",
                known_at=known_at,
                basis=basis,
                version_key=key,
                source_id=row.path,
            )
        )
    return facts
