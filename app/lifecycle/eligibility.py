"""Date eligibility of document versions: which version is in force on ``as_of`` (Task 14).

``lifecycle_at(facts, checkpoint)`` keeps only the facts learned by the checkpoint and resolves,
for every version known then, its identity, remaining sources, deletion and validity.
``evaluate(facts, checkpoint, as_of)`` then decides each version for one date. ``as_of`` and the
checkpoint are independent inputs: one is when the rules must apply, the other is how much
history is known.

Rules (decisions D71-D80):

- Validity is ``[valid_from, ends_on)``. A start, or an end, is either known from established
  facts, or unknown (missing, unverified or conflicting). An end can also be an established open
  end. Unknown is never treated as open, and an unknown start or end is never eligible.
- Status labels are not dates; only ``ValidityEnd`` facts close validity. Compatible end facts
  combine to the earliest date; two dates for one cause conflict unless one explicitly corrects
  the other. A supersession must end on its successor's start and needs the successor known.
- Version deletion removes the version from operative and history results; removing one source
  location does not. Identity collisions stay blocked until a later checkpoint reassesses them.
- Two versions of one document in force on the same date are both blocked, never picked by
  recency.

This is document-version validity only. It does not establish citation eligibility: OCR text
stays restricted by D57 whatever this module decides.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from enum import StrEnum

from app.lifecycle.facts import (
    Checkpoint,
    EndCause,
    Evidence,
    IdentityAssessed,
    LifecycleFact,
    LifecycleFactError,
    OpenEnd,
    SourceAttached,
    SourceRemoved,
    ValidityEnd,
    ValidityStart,
    VersionDeleted,
    VersionRecorded,
)
from app.storage.catalog_models import VersionIdentityState


class UnknownReason(StrEnum):
    MISSING = "missing"
    UNVERIFIED = "unverified"
    CONFLICTING = "conflicting"
    SUCCESSOR_UNAVAILABLE = "successor_unavailable"
    SUCCESSOR_START_MISMATCH = "successor_start_mismatch"
    END_NOT_AFTER_START = "end_not_after_start"


@dataclass(frozen=True, slots=True)
class KnownStart:
    valid_from: date
    fact_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UnknownStart:
    reason: UnknownReason


@dataclass(frozen=True, slots=True)
class KnownEnd:
    """The first day the version is no longer in force, and every cause ending it that day."""

    ends_on: date
    causes: tuple[EndCause, ...]
    fact_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EstablishedOpenEnd:
    fact_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UnknownEnd:
    reason: UnknownReason


Start = KnownStart | UnknownStart
End = KnownEnd | EstablishedOpenEnd | UnknownEnd


class Reason(StrEnum):
    """The outcome for one version on one date; only ``ELIGIBLE`` lets it be used as evidence."""

    ELIGIBLE = "eligible"
    DELETED = "deleted"
    NO_AVAILABLE_SOURCE = "no_available_source"
    IDENTITY_COLLISION = "identity_collision"
    IDENTITY_UNRESOLVED = "identity_unresolved"
    START_UNKNOWN = "start_unknown"
    NOT_YET_EFFECTIVE = "not_yet_effective"
    RETIRED = EndCause.RETIRED.value
    EXPIRED = EndCause.EXPIRED.value
    SUPERSEDED = EndCause.SUPERSEDED.value
    END_UNKNOWN = "end_unknown"
    OVERLAPPING_VERSIONS = "overlapping_versions"


@dataclass(frozen=True, slots=True)
class VersionState:
    """What is known about one version at one checkpoint."""

    version_key: str
    doc_id: str
    checkpoint: Checkpoint
    first_known_at: Checkpoint
    identity: VersionIdentityState | None  # None: never assessed, or assessments disagree
    sources: frozenset[str]
    removed_sources: frozenset[str]
    deleted: bool
    start: Start
    end: End
    dates_provisional: bool = False  # a date fact in use rests on one source or an inference


@dataclass(frozen=True, slots=True)
class EligibilityDecision:
    state: VersionState
    as_of: date
    reason: Reason

    @property
    def eligible(self) -> bool:
        return self.reason is Reason.ELIGIBLE

    @property
    def version_key(self) -> str:
        return self.state.version_key

    @property
    def doc_id(self) -> str:
        return self.state.doc_id

    @property
    def provisional(self) -> bool:
        """The version's dates or identity are not confirmed. Never changes the decision."""
        return (
            self.state.dates_provisional or self.state.identity is VersionIdentityState.PROVISIONAL
        )


_USABLE_IDENTITY = frozenset({VersionIdentityState.CONFIRMED, VersionIdentityState.PROVISIONAL})


def lifecycle_at(facts: Iterable[LifecycleFact], checkpoint: Checkpoint) -> dict[str, VersionState]:
    """Resolve every version known at ``checkpoint`` from the facts learned by then."""
    if not isinstance(checkpoint, Checkpoint):
        raise TypeError("checkpoint must be a Checkpoint")
    every = list(facts)
    _require_unique_ids(every)
    # Stable sort: facts of one checkpoint keep their supplied (event line) order.
    visible = sorted((f for f in every if f.known_at <= checkpoint), key=lambda f: f.known_at)
    corrected = _corrected_ids(visible)

    recorded: dict[str, VersionRecorded] = {}
    for fact in visible:
        if isinstance(fact, VersionRecorded):
            recorded.setdefault(fact.version_key, fact)
    grouped: dict[str, list[LifecycleFact]] = {key: [] for key in recorded}
    for fact in visible:
        if isinstance(fact, VersionRecorded):
            continue
        if fact.version_key not in grouped:
            raise LifecycleFactError(
                f"fact {fact.fact_id} is about {fact.version_key}, "
                f"which is not recorded at {checkpoint.name}"
            )
        if fact.fact_id not in corrected:
            grouped[fact.version_key].append(fact)

    starts = {key: _start(group) for key, group in grouped.items()}
    states: dict[str, VersionState] = {}
    for key, group in grouped.items():
        sources, removed = _sources(key, group)
        states[key] = VersionState(
            version_key=key,
            doc_id=recorded[key].doc_id,
            checkpoint=checkpoint,
            first_known_at=recorded[key].known_at,
            identity=_identity(group),
            sources=sources,
            removed_sources=removed,
            deleted=any(isinstance(f, VersionDeleted) for f in group),
            start=starts[key],
            end=_end(key, group, starts),
            dates_provisional=_provisional(group),
        )
    return states


def decide(state: VersionState, as_of: date) -> EligibilityDecision:
    """Decide one version for one date (overlap with other versions is checked by ``evaluate``)."""
    _require_as_of(as_of)
    return EligibilityDecision(state=state, as_of=as_of, reason=_reason(state, as_of))


def evaluate(
    facts: Iterable[LifecycleFact], checkpoint: Checkpoint, as_of: date
) -> dict[str, EligibilityDecision]:
    """Decide every version known at ``checkpoint`` for ``as_of``, blocking overlaps."""
    _require_as_of(as_of)
    decisions = {
        key: decide(state, as_of) for key, state in lifecycle_at(facts, checkpoint).items()
    }
    in_force = Counter(d.doc_id for d in decisions.values() if d.eligible)
    return {
        key: replace(d, reason=Reason.OVERLAPPING_VERSIONS)
        if d.eligible and in_force[d.doc_id] > 1
        else d
        for key, d in decisions.items()
    }


def history_versions(
    facts: Iterable[LifecycleFact], checkpoint: Checkpoint
) -> dict[str, VersionState]:
    """Versions a lineage question may inspect: known, not deleted, with a source and an identity.

    Retired, superseded and not-yet-effective versions stay; callers must not present them as
    operative on dates outside their validity.
    """
    return {
        key: state
        for key, state in lifecycle_at(facts, checkpoint).items()
        if not state.deleted and state.sources and state.identity in _USABLE_IDENTITY
    }


def _reason(state: VersionState, as_of: date) -> Reason:
    if state.deleted:
        return Reason.DELETED
    if not state.sources:
        return Reason.NO_AVAILABLE_SOURCE
    if state.identity is VersionIdentityState.COLLISION:
        return Reason.IDENTITY_COLLISION
    if state.identity is None:
        return Reason.IDENTITY_UNRESOLVED
    if not isinstance(state.start, KnownStart):
        return Reason.START_UNKNOWN
    if as_of < state.start.valid_from:
        return Reason.NOT_YET_EFFECTIVE
    match state.end:
        case KnownEnd(ends_on=ends_on, causes=causes):
            return Reason(causes[0].value) if as_of >= ends_on else Reason.ELIGIBLE
        case EstablishedOpenEnd():
            return Reason.ELIGIBLE
        case UnknownEnd():
            return Reason.END_UNKNOWN


def _require_as_of(as_of: object) -> None:
    if isinstance(as_of, datetime) or not isinstance(as_of, date):
        raise TypeError(f"as_of must be a calendar date, not {type(as_of).__name__}")


def _require_unique_ids(facts: Sequence[LifecycleFact]) -> None:
    seen: set[str] = set()
    for fact in facts:
        if fact.fact_id in seen:
            raise LifecycleFactError(f"duplicate fact_id {fact.fact_id!r}")
        seen.add(fact.fact_id)


def _corrected_ids(visible: Sequence[LifecycleFact]) -> set[str]:
    """IDs of facts replaced by an explicit correction visible at this checkpoint."""
    by_id = {fact.fact_id: fact for fact in visible}
    corrected: set[str] = set()
    for fact in visible:
        if not isinstance(fact, ValidityStart | ValidityEnd) or fact.corrects is None:
            continue
        target = by_id.get(fact.corrects)
        if target is None:
            raise LifecycleFactError(
                f"{fact.fact_id} corrects {fact.corrects!r}, which is not a known fact"
            )
        if type(target) is not type(fact) or target.version_key != fact.version_key:
            raise LifecycleFactError(
                f"{fact.fact_id} can only correct a fact of the same kind and version"
            )
        if (
            isinstance(fact, ValidityEnd)
            and isinstance(target, ValidityEnd)
            and target.cause is not fact.cause
        ):
            raise LifecycleFactError(f"{fact.fact_id}: a correction must keep the end cause")
        if target.known_at > fact.known_at:
            raise LifecycleFactError(f"{fact.fact_id} cannot correct a fact learned later")
        corrected.add(target.fact_id)
    return corrected


def _sources(key: str, group: Sequence[LifecycleFact]) -> tuple[frozenset[str], frozenset[str]]:
    sources: set[str] = set()
    removed: set[str] = set()
    for fact in group:
        if isinstance(fact, SourceAttached):
            sources.add(fact.source_id)
            removed.discard(fact.source_id)
        elif isinstance(fact, SourceRemoved):
            if fact.source_id not in sources:
                raise LifecycleFactError(
                    f"{fact.fact_id} removes source {fact.source_id!r}, which {key} does not have"
                )
            sources.discard(fact.source_id)
            removed.add(fact.source_id)
    return frozenset(sources), frozenset(removed)


def _identity(group: Sequence[LifecycleFact]) -> VersionIdentityState | None:
    """The assessment of the latest checkpoint that made one; disagreement there is unresolved."""
    assessments = [f for f in group if isinstance(f, IdentityAssessed)]
    if not assessments:
        return None
    latest = max(f.known_at for f in assessments)
    states = {f.state for f in assessments if f.known_at == latest}
    return states.pop() if len(states) == 1 else None


def _provisional(group: Sequence[LifecycleFact]) -> bool:
    """Whether a start, an end or (with no end) an open end in use is provisional."""
    dated = [f for f in group if isinstance(f, ValidityStart | ValidityEnd)]
    if not any(isinstance(f, ValidityEnd) for f in dated):
        return any(
            f.evidence is Evidence.PROVISIONAL
            for f in (*dated, *(f for f in group if isinstance(f, OpenEnd)))
        )
    return any(f.evidence is Evidence.PROVISIONAL for f in dated)


def _start(group: Sequence[LifecycleFact]) -> Start:
    starts = [f for f in group if isinstance(f, ValidityStart)]
    if not starts:
        return UnknownStart(UnknownReason.MISSING)
    if any(f.evidence is Evidence.UNVERIFIED for f in starts):
        return UnknownStart(UnknownReason.UNVERIFIED)
    dates = {f.valid_from for f in starts}
    if len(dates) > 1:
        return UnknownStart(UnknownReason.CONFLICTING)
    return KnownStart(dates.pop(), tuple(f.fact_id for f in starts))


def _end(key: str, group: Sequence[LifecycleFact], starts: dict[str, Start]) -> End:
    ends = [f for f in group if isinstance(f, ValidityEnd)]
    if not ends:
        opens = tuple(f.fact_id for f in group if isinstance(f, OpenEnd))
        return EstablishedOpenEnd(opens) if opens else UnknownEnd(UnknownReason.MISSING)
    if any(f.evidence is Evidence.UNVERIFIED for f in ends):
        return UnknownEnd(UnknownReason.UNVERIFIED)
    dates_by_cause: dict[EndCause, set[date]] = {}
    for fact in ends:
        dates_by_cause.setdefault(fact.cause, set()).add(fact.ends_on)
    if any(len(dates) > 1 for dates in dates_by_cause.values()):
        return UnknownEnd(UnknownReason.CONFLICTING)
    for fact in ends:
        if fact.successor_key is None:
            continue
        successor_start = starts.get(fact.successor_key)
        if successor_start is None:
            return UnknownEnd(UnknownReason.SUCCESSOR_UNAVAILABLE)
        if isinstance(successor_start, KnownStart) and successor_start.valid_from != fact.ends_on:
            return UnknownEnd(UnknownReason.SUCCESSOR_START_MISMATCH)
    earliest = min(f.ends_on for f in ends)
    own_start = starts[key]
    if isinstance(own_start, KnownStart) and earliest <= own_start.valid_from:
        return UnknownEnd(UnknownReason.END_NOT_AFTER_START)
    causes = tuple(cause for cause in EndCause if earliest in dates_by_cause.get(cause, ()))
    return KnownEnd(earliest, causes, tuple(f.fact_id for f in ends))
