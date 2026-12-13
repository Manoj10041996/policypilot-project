"""Hand-written lifecycle facts for the Task 14 tests (no supplied data is read)."""

from datetime import date
from itertools import count

from app.lifecycle.facts import (
    BASELINE,
    Checkpoint,
    EndCause,
    Evidence,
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
from app.storage.catalog_models import VersionIdentityState

R1 = Checkpoint.after_release(1)
R2 = Checkpoint.after_release(2)
R3 = Checkpoint.after_release(3)
CONFIRMED = VersionIdentityState.CONFIRMED
COLLISION = VersionIdentityState.COLLISION

_ids = count(1)


def _next_id(prefix: str) -> str:
    return f"{prefix}-{next(_ids)}"


def key(doc_id: str, version: int) -> str:
    return f"{doc_id}@v{version}"


def recorded(
    doc_id: str,
    version: int,
    *,
    at: Checkpoint = BASELINE,
    identity: VersionIdentityState | None = CONFIRMED,
    sources: tuple[str, ...] = ("primary",),
) -> list[LifecycleFact]:
    """A version learned at ``at``, with its source locations and identity assessment."""
    version_key = key(doc_id, version)
    facts: list[LifecycleFact] = [
        VersionRecorded(
            fact_id=_next_id("recorded"), known_at=at, basis="test", doc_id=doc_id, version=version
        )
    ]
    facts += [
        SourceAttached(
            fact_id=_next_id("source"),
            known_at=at,
            basis="test",
            version_key=version_key,
            source_id=source,
        )
        for source in sources
    ]
    if identity is not None:
        facts.append(assessed(version_key, identity, at=at))
    return facts


def assessed(
    version_key: str, state: VersionIdentityState, *, at: Checkpoint = BASELINE
) -> IdentityAssessed:
    return IdentityAssessed(
        fact_id=_next_id("identity"),
        known_at=at,
        basis="test",
        version_key=version_key,
        state=state,
    )


def start(
    version_key: str,
    valid_from: date,
    *,
    at: Checkpoint = BASELINE,
    evidence: Evidence = Evidence.ESTABLISHED,
    fact_id: str | None = None,
    corrects: str | None = None,
) -> ValidityStart:
    return ValidityStart(
        fact_id=fact_id or _next_id("start"),
        known_at=at,
        basis="test",
        version_key=version_key,
        valid_from=valid_from,
        evidence=evidence,
        corrects=corrects,
    )


def end(
    version_key: str,
    cause: EndCause,
    ends_on: date,
    *,
    at: Checkpoint = BASELINE,
    successor: str | None = None,
    evidence: Evidence = Evidence.ESTABLISHED,
    fact_id: str | None = None,
    corrects: str | None = None,
) -> ValidityEnd:
    return ValidityEnd(
        fact_id=fact_id or _next_id("end"),
        known_at=at,
        basis="test",
        version_key=version_key,
        cause=cause,
        ends_on=ends_on,
        successor_key=successor,
        evidence=evidence,
        corrects=corrects,
    )


def open_end(
    version_key: str, *, at: Checkpoint = BASELINE, evidence: Evidence = Evidence.ESTABLISHED
) -> OpenEnd:
    return OpenEnd(
        fact_id=_next_id("open"),
        known_at=at,
        basis="test",
        version_key=version_key,
        evidence=evidence,
    )


def remove_source(version_key: str, source_id: str, *, at: Checkpoint) -> SourceRemoved:
    return SourceRemoved(
        fact_id=_next_id("removed"),
        known_at=at,
        basis="test",
        version_key=version_key,
        source_id=source_id,
    )


def delete_version(version_key: str, *, at: Checkpoint) -> VersionDeleted:
    return VersionDeleted(
        fact_id=_next_id("deleted"), known_at=at, basis="test", version_key=version_key
    )


def in_force(
    doc_id: str,
    version: int,
    valid_from: date,
    *,
    at: Checkpoint = BASELINE,
    sources: tuple[str, ...] = ("primary",),
) -> list[LifecycleFact]:
    """A confirmed version with an established start and an established open end."""
    version_key = key(doc_id, version)
    return [
        *recorded(doc_id, version, at=at, sources=sources),
        start(version_key, valid_from, at=at),
        open_end(version_key, at=at),
    ]
