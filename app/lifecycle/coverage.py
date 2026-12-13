"""Which baseline versions have established validity, and why the others do not.

A report over the derived facts, as the eligibility engine resolves them; it decides nothing
itself. Every version is in exactly one category and every file is listed:

- **confirmed**: identity, start and end (or open end) all rest on established evidence;
- **provisional**: usable, but something rests on one source or an inference;
- **unresolved**: a start or an end is unknown, so the version is never evidence;
- **blocked**: identity collision, or a file with no usable identity.
"""

from collections import Counter
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, computed_field

from app.lifecycle.baseline import BaselineFacts, BaselineInventory, FindingCode
from app.lifecycle.eligibility import (
    EstablishedOpenEnd,
    KnownEnd,
    KnownStart,
    UnknownEnd,
    UnknownStart,
    VersionState,
    lifecycle_at,
)
from app.lifecycle.facts import BASELINE, Evidence, LifecycleFact, OpenEnd, ValidityEnd
from app.storage.catalog_models import VersionIdentityState, version_key

_REASONS = frozenset(
    {
        FindingCode.START_NOT_CONFIRMED,
        FindingCode.SUPERSESSION_DATE_MISMATCH,
        FindingCode.SUCCESSOR_START_NOT_CONFIRMED,
        FindingCode.INFERENCE_REFUSED,
        FindingCode.OPEN_END_WITHHELD,
    }
)


class Category(StrEnum):
    CONFIRMED = "confirmed"
    PROVISIONAL = "provisional"
    UNRESOLVED = "unresolved"
    BLOCKED = "blocked"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Boundary(_Frozen):
    kind: str  # start: known | unknown; end: open | superseded | expired | retired | unknown
    date: date | None
    confidence: Literal["established", "provisional"] | None
    basis: str


class VersionCoverage(_Frozen):
    version_key: str
    category: Category
    identity: str
    start: Boundary
    end: Boundary
    reasons: tuple[str, ...]  # why anything is unknown


class FileCoverage(_Frozen):
    path: str
    version_key: str | None
    identity_status: str | None
    category: Category
    reason: str


class LifecycleCoverage(_Frozen):
    versions: tuple[VersionCoverage, ...]
    files: tuple[FileCoverage, ...]
    expected_versions: int
    expected_files: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def counts(self) -> dict[str, int]:
        found = Counter(v.category for v in self.versions)
        return {c.value: found[c] for c in Category}

    @computed_field  # type: ignore[prop-decorator]
    @property
    def file_counts(self) -> dict[str, int]:
        found = Counter(f.category for f in self.files)
        return {c.value: found[c] for c in Category}

    @computed_field  # type: ignore[prop-decorator]
    @property
    def accounted(self) -> bool:
        keys = {v.version_key for v in self.versions}
        paths = {f.path for f in self.files}
        return (
            len(keys) == len(self.versions) == self.expected_versions
            and len(paths) == len(self.files) == self.expected_files
        )


def _confidence(
    fact_ids: tuple[str, ...], facts: dict[str, LifecycleFact]
) -> Literal["established", "provisional"]:
    weak = any(
        getattr(facts[i], "evidence", Evidence.ESTABLISHED) is Evidence.PROVISIONAL
        for i in fact_ids
    )
    return "provisional" if weak else "established"


def _basis(fact_ids: tuple[str, ...], facts: dict[str, LifecycleFact]) -> str:
    return "; ".join(dict.fromkeys(facts[i].basis for i in fact_ids))


def _start(state: VersionState, facts: dict[str, LifecycleFact]) -> Boundary:
    match state.start:
        case KnownStart(valid_from=day, fact_ids=ids):
            return Boundary(
                kind="known", date=day, confidence=_confidence(ids, facts), basis=_basis(ids, facts)
            )
        case UnknownStart(reason=reason):
            return Boundary(kind="unknown", date=None, confidence=None, basis=reason.value)


def _end(state: VersionState, facts: dict[str, LifecycleFact]) -> Boundary:
    match state.end:
        case KnownEnd(ends_on=day, causes=causes, fact_ids=ids):
            used = tuple(
                i for i in ids if isinstance(fact := facts[i], ValidityEnd) and fact.ends_on == day
            )
            return Boundary(
                kind=causes[0].value,
                date=day,
                confidence=_confidence(used, facts),
                basis=_basis(used, facts),
            )
        case EstablishedOpenEnd(fact_ids=ids):
            assert all(isinstance(facts[i], OpenEnd) for i in ids)
            return Boundary(
                kind="open", date=None, confidence=_confidence(ids, facts), basis=_basis(ids, facts)
            )
        case UnknownEnd(reason=reason):
            return Boundary(kind="unknown", date=None, confidence=None, basis=reason.value)


def _category(state: VersionState, start: Boundary, end: Boundary) -> Category:
    if state.identity is VersionIdentityState.COLLISION:
        return Category.BLOCKED
    if start.kind == "unknown" or end.kind == "unknown":
        return Category.UNRESOLVED
    weak = state.identity is not VersionIdentityState.CONFIRMED or "provisional" in (
        start.confidence,
        end.confidence,
    )
    return Category.PROVISIONAL if weak else Category.CONFIRMED


def build_coverage(inventory: BaselineInventory, derived: BaselineFacts) -> LifecycleCoverage:
    facts = {fact.fact_id: fact for fact in derived.facts}
    states = lifecycle_at(derived.facts, BASELINE)
    claims: dict[str, list[str]] = {}
    reasons: dict[str, list[str]] = {}
    for finding in derived.findings:
        if finding.code is FindingCode.UNRESOLVED_END_STATEMENT and finding.version_key:
            reasons.setdefault(finding.version_key, []).append(
                f"{finding.code.value}: {finding.detail}"
            )
        elif finding.code is FindingCode.UNRESOLVED_END_STATEMENT and finding.doc_id:
            claims.setdefault(finding.doc_id, []).append(f"{finding.code.value}: {finding.detail}")
        elif finding.code in _REASONS and finding.version_key:
            reasons.setdefault(finding.version_key, []).append(
                f"{finding.code.value}: {finding.detail}"
            )
    versions: dict[str, VersionCoverage] = {}
    for key, state in sorted(states.items()):
        start, end = _start(state, facts), _end(state, facts)
        category = _category(state, start, end)
        why: list[str] = []
        if category is Category.BLOCKED:
            why = ["identity collision: two different files claim this document and version"]
        if category in (Category.UNRESOLVED, Category.BLOCKED):
            why = [*why, *reasons.get(key, []), *claims.get(state.doc_id, [])]
        versions[key] = VersionCoverage(
            version_key=key,
            category=category,
            identity=state.identity.value if state.identity else "unassessed",
            start=start,
            end=end,
            reasons=tuple(why),
        )
    files = []
    for item in sorted(inventory.files, key=lambda f: f.path):
        status = item.identity_status.value if item.identity_status else None
        held = versions.get(item.version_key) if item.version_key else None
        files.append(
            FileCoverage(
                path=item.path,
                version_key=item.version_key,
                identity_status=status,
                category=held.category if held else Category.BLOCKED,
                reason=f"holds {held.version_key}"
                if held
                else f"no usable identity ({status or 'unmapped'})",
            )
        )
    return LifecycleCoverage(
        versions=tuple(versions.values()),
        files=tuple(files),
        expected_versions=len({version_key(v.doc_id, v.version) for v in inventory.versions}),
        expected_files=len(inventory.files),
    )
