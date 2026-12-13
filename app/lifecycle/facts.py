"""Lifecycle facts: what is known about a document version, and from which checkpoint (Task 14).

Two clocks are kept apart:

- A **checkpoint** says how much history is known: the baseline corpus, then the state after
  each change release. Every fact records the checkpoint it was learned at (``known_at``), and a
  question answered at an earlier checkpoint never sees it.
- A version's **validity** says when it applies. It is half-open, ``[valid_from, ends_on)``: the
  version is in force on ``valid_from`` and no longer in force on ``ends_on``.

Learning a fact early never makes it apply early, and learning it late does not stop it applying
to earlier dates. This is document-version validity only; when a rule inside a document takes
effect (the rule table) is a separate, later concern.

Facts are plain, validated values. Deciding what they mean together is
``app.lifecycle.eligibility``.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum

from app.storage.catalog_models import VersionIdentityState, version_key


class LifecycleFactError(ValueError):
    """The facts are inconsistent with each other (not merely unresolved)."""


@dataclass(frozen=True, order=True, slots=True)
class Checkpoint:
    """How much history is known: 0 is the baseline, N is the state after release N."""

    sequence: int

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise TypeError("checkpoint sequence must be an integer")
        if self.sequence < 0:
            raise ValueError("checkpoint sequence cannot be negative")

    @classmethod
    def after_release(cls, release: int) -> "Checkpoint":
        if isinstance(release, int) and not isinstance(release, bool) and release < 1:
            raise ValueError("release numbers start at 1")
        return cls(release)

    @property
    def name(self) -> str:
        return "baseline" if self.sequence == 0 else f"release_{self.sequence}"


BASELINE = Checkpoint(0)


class Evidence(StrEnum):
    """How well a date fact is supported.

    ``PROVISIONAL`` (one source, or an inference) dates a version exactly as ``ESTABLISHED`` does
    but stays marked, so it is never presented as confirmed. ``UNVERIFIED`` is only a candidate
    and leaves the boundary unresolved.
    """

    ESTABLISHED = "established"
    PROVISIONAL = "provisional"
    UNVERIFIED = "unverified"


class EndCause(StrEnum):
    """Why a version stops being in force. The order is the reporting order for ties."""

    RETIRED = "retired"
    EXPIRED = "expired"
    SUPERSEDED = "superseded"


def first_day_not_in_force(last_day_in_force: date) -> date:
    """Convert "in force until and including X" into the exclusive end date ``X + 1 day``."""
    _require_date("last_day_in_force", last_day_in_force)
    return last_day_in_force + timedelta(days=1)


def _require_date(name: str, value: object) -> None:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(f"{name} must be a calendar date, not {type(value).__name__}")


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


@dataclass(frozen=True, kw_only=True, slots=True)
class _Fact:
    fact_id: str
    known_at: Checkpoint
    basis: str

    def __post_init__(self) -> None:
        _require_text("fact_id", self.fact_id)
        _require_text("basis", self.basis)
        if not isinstance(self.known_at, Checkpoint):
            raise TypeError("known_at must be a Checkpoint")


@dataclass(frozen=True, kw_only=True, slots=True)
class _VersionFact(_Fact):
    version_key: str

    def __post_init__(self) -> None:
        super(_VersionFact, self).__post_init__()
        _require_text("version_key", self.version_key)


@dataclass(frozen=True, kw_only=True, slots=True)
class VersionRecorded(_Fact):
    """The logical version ``doc_id@vN`` is known from this checkpoint."""

    doc_id: str
    version: int

    def __post_init__(self) -> None:
        super(VersionRecorded, self).__post_init__()
        version_key(self.doc_id, self.version)  # validates both

    @property
    def version_key(self) -> str:
        return version_key(self.doc_id, self.version)


@dataclass(frozen=True, kw_only=True, slots=True)
class SourceAttached(_VersionFact):
    """A source location (file, path) holds evidence of the version."""

    source_id: str

    def __post_init__(self) -> None:
        super(SourceAttached, self).__post_init__()
        _require_text("source_id", self.source_id)


@dataclass(frozen=True, kw_only=True, slots=True)
class SourceRemoved(_VersionFact):
    """One source location was removed (a path-specific DELETE); the version itself remains."""

    source_id: str

    def __post_init__(self) -> None:
        super(SourceRemoved, self).__post_init__()
        _require_text("source_id", self.source_id)


@dataclass(frozen=True, kw_only=True, slots=True)
class VersionDeleted(_VersionFact):
    """The whole logical version was deleted; only audit facts remain."""


@dataclass(frozen=True, kw_only=True, slots=True)
class IdentityAssessed(_VersionFact):
    """The identity assessment made at this checkpoint (replaces earlier assessments)."""

    state: VersionIdentityState


@dataclass(frozen=True, kw_only=True, slots=True)
class ValidityStart(_VersionFact):
    """The version is in force from ``valid_from`` (inclusive)."""

    valid_from: date
    evidence: Evidence = Evidence.ESTABLISHED
    corrects: str | None = None

    def __post_init__(self) -> None:
        super(ValidityStart, self).__post_init__()
        _require_date("valid_from", self.valid_from)


@dataclass(frozen=True, kw_only=True, slots=True)
class ValidityEnd(_VersionFact):
    """The version is no longer in force from ``ends_on`` (exclusive end).

    ``SUPERSEDED`` names its successor and must end on the successor's start. For an expiry
    stated as a last day in force, pass ``first_day_not_in_force(last_day)``.
    """

    cause: EndCause
    ends_on: date
    successor_key: str | None = None
    evidence: Evidence = Evidence.ESTABLISHED
    corrects: str | None = field(default=None)

    def __post_init__(self) -> None:
        super(ValidityEnd, self).__post_init__()
        _require_date("ends_on", self.ends_on)
        if self.cause is EndCause.SUPERSEDED:
            if self.successor_key is None or self.successor_key == self.version_key:
                raise ValueError("a supersession must name a different successor version")
        elif self.successor_key is not None:
            raise ValueError(f"a {self.cause.value} end cannot name a successor")


@dataclass(frozen=True, kw_only=True, slots=True)
class OpenEnd(_VersionFact):
    """It is established that no end of validity was known when this fact was recorded."""

    evidence: Evidence = Evidence.ESTABLISHED


LifecycleFact = (
    VersionRecorded
    | SourceAttached
    | SourceRemoved
    | VersionDeleted
    | IdentityAssessed
    | ValidityStart
    | ValidityEnd
    | OpenEnd
)
