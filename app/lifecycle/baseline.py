"""Baseline lifecycle facts for the whole corpus, from catalog evidence (rule set A).

``read_baseline_inventory`` reads the version catalog; ``derive_baseline_facts`` is pure and turns
that evidence into the facts ``app.lifecycle.eligibility`` understands. Nothing is written
anywhere, and nothing is invented: where evidence is unclear no fact is produced, so the boundary
is unknown, which eligibility never treats as eligible. Findings say why. Release events are not
read here (``app.lifecycle.release_facts`` adds them on top).

**Start.** The effective date on which registry and document agree is *established*; a date only
one of them states is *provisional*; a disputed or missing date is unknown.

**End**, in this order:

1. What documents state (``app.lifecycle.evidence``): a "Supersedes" row whose date equals the
   predecessor's start; a "Replaces" row, ending the latest version of the replaced document when
   the replacing document starts (two replacing documents are ambiguous); a dated expiry or
   withdrawal.
2. Inferred, always provisional: the registry marks the version superseded and the next version of
   the same document -- same title and type, identity not in collision -- has a later known start,
   and nothing contradicts it.
3. Open: no later version, no replacement, the status (registry, else document) is active or
   final, and nothing contradicts it.
4. Otherwise unknown.

An unresolved ending statement about a document leaves all of its ends unknown. An unread file, an
unidentified file of the family, or a registry row without a version additionally withholds
inferences and open ends. Version numbers alone, file dates and recency decide nothing.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from typing import Final

from app.lifecycle.evidence import InventoryFile, Statement, StatementKind, read_statements
from app.lifecycle.facts import (
    BASELINE,
    EndCause,
    Evidence,
    IdentityAssessed,
    LifecycleFact,
    OpenEnd,
    SourceAttached,
    ValidityEnd,
    ValidityStart,
    VersionRecorded,
    first_day_not_in_force,
)
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import (
    CatalogField,
    Confirmation,
    EventKind,
    IdentityStatus,
    VersionIdentityState,
    version_key,
)

__all__ = [
    "BaselineEvidenceError",
    "BaselineFacts",
    "BaselineInventory",
    "FamilyFacts",
    "FamilyInventory",
    "Finding",
    "FindingCode",
    "InventoryFile",
    "VersionEvidence",
    "derive_baseline_facts",
    "derive_family_facts",
    "read_baseline_inventory",
    "read_family_inventory",
]

_OPEN_STATUSES: Final = frozenset({"active", "final"})


class BaselineEvidenceError(ValueError):
    """The evidence cannot be used for a baseline derivation at all."""


class FindingCode(StrEnum):
    START_ESTABLISHED = "start_established"
    START_PROVISIONAL = "start_provisional"
    START_NOT_CONFIRMED = "start_not_confirmed"
    SUPERSEDED_BY = "superseded_by"
    REPLACED_BY = "replaced_by"
    EXPIRY_STATED = "expiry_stated"
    RETIREMENT_STATED = "retirement_stated"
    END_INFERRED = "end_inferred"
    INFERENCE_REFUSED = "inference_refused"
    SUPERSESSION_DATE_MISMATCH = "supersession_date_mismatch"
    SUCCESSOR_START_NOT_CONFIRMED = "successor_start_not_confirmed"
    STATEMENT_DISMISSED = "statement_dismissed"
    UNRESOLVED_END_STATEMENT = "unresolved_end_statement"
    OPEN_END_ESTABLISHED = "open_end_established"
    OPEN_END_WITHHELD = "open_end_withheld"
    END_UNKNOWN = "end_unknown"


@dataclass(frozen=True, slots=True)
class Finding:
    code: FindingCode
    version_key: str | None
    detail: str
    doc_id: str | None = None


@dataclass(frozen=True, slots=True)
class VersionEvidence:
    version: int
    identity: VersionIdentityState
    effective_date: date | None
    effective_date_confirmation: Confirmation
    status: str | None
    status_confirmation: Confirmation
    registry_status: str | None = None  # as the registry words it; "conflicting" if rows differ
    title: str | None = None
    document_type: str | None = None
    doc_id: str = ""


@dataclass(frozen=True, slots=True)
class BaselineInventory:
    versions: tuple[VersionEvidence, ...]  # every baseline version, each with its doc_id
    files: tuple[InventoryFile, ...]  # every baseline file
    registry_versions: Mapping[str, tuple[str, ...]]  # version values of each document's rows


@dataclass(frozen=True, slots=True)
class FamilyInventory:
    doc_id: str
    versions: tuple[VersionEvidence, ...]
    files: tuple[InventoryFile, ...]  # every baseline file
    registry_versions: tuple[str, ...]  # version values of the registry rows naming the document


@dataclass(frozen=True, slots=True)
class BaselineFacts:
    facts: tuple[LifecycleFact, ...]
    findings: tuple[Finding, ...]


FamilyFacts = BaselineFacts


def read_baseline_inventory(catalog: VersionCatalog) -> BaselineInventory:
    """Read the baseline evidence. The catalog is only queried.

    Only what the baseline event recorded is read, so in a release state the later versions,
    files and path replacements do not change the baseline facts.
    """
    baseline = [e.event_id for e in catalog.events() if e.kind is EventKind.BASELINE_SNAPSHOT]
    if len(baseline) != 1:
        raise BaselineEvidenceError("the catalog does not hold exactly one baseline")
    versions = []
    for stored in (v for v in catalog.versions() if v.first_event_id == baseline[0]):
        fields = {f.field: f for f in stored.record.fields}
        effective, status = fields[CatalogField.EFFECTIVE_DATE], fields[CatalogField.STATUS]
        worded = {e.registry_raw.strip().casefold() for e in status.evidence if e.registry_raw}
        worded.discard("")
        versions.append(
            VersionEvidence(
                doc_id=stored.record.doc_id,
                version=stored.record.version,
                identity=stored.record.identity_state,
                effective_date=(
                    date.fromisoformat(effective.selected_value)
                    if effective.selected_value
                    else None
                ),
                effective_date_confirmation=effective.confirmation,
                status=status.selected_value,
                status_confirmation=status.confirmation,
                registry_status="conflicting" if len(worded) > 1 else next(iter(worded), None),
                title=fields[CatalogField.TITLE].selected_value,
                document_type=stored.record.classification.document_type,
            )
        )
    mappings = {m.file_id: m for m in catalog.mappings() if m.opened_by_event == baseline[0]}
    documents = {}
    files = []
    for source in (f for f in catalog.source_files() if f.event_id == baseline[0]):
        document = None
        if source.text_id is not None:
            if source.text_id not in documents:
                documents[source.text_id] = catalog.text_document(source.text_id)
            document = documents[source.text_id]
        mapping = mappings.get(source.file_id)
        files.append(
            InventoryFile(
                path=source.path,
                document=document,
                version_key=mapping.version_key if mapping else None,
                identity_status=mapping.identity_status if mapping else None,
                doc_id_candidate=mapping.doc_id_candidate if mapping else None,
            )
        )
    registry: dict[str, list[str]] = {}
    for row in catalog.registry_rows():
        doc_id = row.record.doc_id
        if row.event_id != baseline[0] or not doc_id:
            continue
        mapping = mappings.get(row.file_id) if row.file_id is not None else None
        identified = mapping is not None and (mapping.version_key or "").startswith(f"{doc_id}@v")
        if row.record.version.strip() or not identified:
            registry.setdefault(doc_id, []).append(row.record.version)
    return BaselineInventory(
        tuple(versions), tuple(files), {k: tuple(v) for k, v in registry.items()}
    )


def read_family_inventory(catalog: VersionCatalog, doc_id: str) -> FamilyInventory:
    """One document's share of the baseline inventory."""
    whole = read_baseline_inventory(catalog)
    return FamilyInventory(
        doc_id,
        tuple(v for v in whole.versions if v.doc_id == doc_id),
        whole.files,
        whole.registry_versions.get(doc_id, ()),
    )


def derive_family_facts(inventory: FamilyInventory) -> FamilyFacts:
    """The rules applied to one document alone.

    Statements in other documents about it still count, but a replacement by another document
    cannot be dated here; use ``derive_baseline_facts`` for anything served.
    """
    if not inventory.versions:
        raise BaselineEvidenceError(f"the baseline holds no version of {inventory.doc_id}")
    return derive_baseline_facts(
        BaselineInventory(
            tuple(replace(v, doc_id=inventory.doc_id) for v in inventory.versions),
            inventory.files,
            {inventory.doc_id: inventory.registry_versions},
        )
    )


def derive_baseline_facts(inventory: BaselineInventory) -> BaselineFacts:
    if not inventory.versions:
        raise BaselineEvidenceError("the baseline holds no version")
    return _Derivation(inventory).run()


class _Derivation:
    def __init__(self, inventory: BaselineInventory) -> None:
        self.inventory = inventory
        self.versions = {
            version_key(v.doc_id, v.version): v
            for v in sorted(inventory.versions, key=lambda v: (v.doc_id, v.version))
        }
        self.families: dict[str, list[str]] = {}
        for key, item in self.versions.items():
            self.families.setdefault(item.doc_id, []).append(key)
        self.statements = read_statements(inventory.files, set(self.families))
        self.facts: list[LifecycleFact] = []
        self.findings: list[Finding] = []
        self.starts: dict[str, tuple[date, Evidence]] = {}
        self.claims: dict[str, list[str]] = {}  # about a whole document
        self.version_claims: dict[str, list[str]] = {}  # about one version of it
        self.unread = [f"unread file {f.path}" for f in inventory.files if f.document is None]

    def note(self, code: FindingCode, doc_id: str, key: str | None, detail: str) -> None:
        self.findings.append(Finding(code, key, detail, doc_id))

    def claim(self, doc_id: str, where: str, text: str, version: int | None = None) -> None:
        detail = f"{where}: {text[:200]}"
        if version is None:
            self.claims.setdefault(doc_id, []).append(where)
            self.note(FindingCode.UNRESOLVED_END_STATEMENT, doc_id, None, detail)
            return
        key = version_key(doc_id, version)
        if key in self.versions:
            self.version_claims.setdefault(key, []).append(where)
            self.note(FindingCode.UNRESOLVED_END_STATEMENT, doc_id, key, detail)

    def about(self, doc_id: str, *kinds: StatementKind) -> list[Statement]:
        return [s for s in self.statements if s.kind in kinds and doc_id in s.targets]

    def run(self) -> BaselineFacts:
        for key, item in self.versions.items():
            self.record(key, item)
        for doc_id in sorted(self.families):
            for statement in self.about(doc_id, StatementKind.CLAIM):
                self.claim(doc_id, statement.where, statement.text, statement.version)
            for statement in self.about(doc_id, StatementKind.DISMISSED):
                self.note(
                    FindingCode.STATEMENT_DISMISSED,
                    doc_id,
                    None,
                    f"{statement.where} ({statement.reason}): {statement.text[:200]}",
                )
            replacers = self.replacers(doc_id)
            for key in self.families[doc_id]:
                self.end(doc_id, key, replacers)
        return BaselineFacts(tuple(self.facts), tuple(self.findings))

    def record(self, key: str, item: VersionEvidence) -> None:
        self.facts.append(
            VersionRecorded(
                fact_id=f"recorded:{key}",
                known_at=BASELINE,
                basis="baseline catalog",
                doc_id=item.doc_id,
                version=item.version,
            )
        )
        self.facts.append(
            IdentityAssessed(
                fact_id=f"identity:{key}",
                known_at=BASELINE,
                basis="baseline catalog",
                version_key=key,
                state=item.identity,
            )
        )
        self.facts.extend(
            SourceAttached(
                fact_id=f"source:{key}:{file.path}",
                known_at=BASELINE,
                basis="baseline catalog",
                version_key=key,
                source_id=file.path,
            )
            for file in self.inventory.files
            if file.version_key == key
        )
        start, confirmation = item.effective_date, item.effective_date_confirmation
        if start is None or confirmation not in (Confirmation.CONFIRMED, Confirmation.PROVISIONAL):
            self.note(
                FindingCode.START_NOT_CONFIRMED,
                item.doc_id,
                key,
                f"effective date is {confirmation.value}",
            )
            return
        confirmed = confirmation is Confirmation.CONFIRMED
        evidence = Evidence.ESTABLISHED if confirmed else Evidence.PROVISIONAL
        self.starts[key] = (start, evidence)
        basis = (
            f"registry and document agree on effective date {start}"
            if confirmed
            else f"only one of registry and document states effective date {start}"
        )
        self.facts.append(
            ValidityStart(
                fact_id=f"start:{key}",
                known_at=BASELINE,
                basis=basis,
                version_key=key,
                valid_from=start,
                evidence=evidence,
            )
        )
        code = FindingCode.START_ESTABLISHED if confirmed else FindingCode.START_PROVISIONAL
        self.note(code, item.doc_id, key, basis)

    def usable(self, key: str | None) -> bool:
        """A version another version may be dated by."""
        return (
            key in self.starts and self.versions[key].identity is not VersionIdentityState.COLLISION
        )

    def replacers(self, doc_id: str) -> tuple[date, str, str] | None | str:
        """``(start, key, where)`` of the one replacing document, a reason it cannot be dated,
        or ``None`` when nothing replaces this document."""
        rows = [
            s
            for s in self.about(doc_id, StatementKind.REPLACES)
            if s.source_key in self.versions and self.versions[s.source_key].doc_id != doc_id
        ]
        documents = sorted({self.versions[str(s.source_key)].doc_id for s in rows})
        if not rows:
            return None
        if len(documents) > 1:
            self.claim(doc_id, rows[0].where, f"replaced by several documents: {documents}")
            return "replaced by several documents"
        dated = sorted(
            (self.starts[str(s.source_key)][0], str(s.source_key), s.where)
            for s in rows
            if self.usable(s.source_key)
        )
        return dated[0] if dated else f"replaced by {documents[0]}, whose start is not known"

    def stated_ends(self, doc_id: str, key: str) -> tuple[list[ValidityEnd], bool]:
        """Ends from "Supersedes" rows and dated statements; ``True`` if evidence contradicts."""
        number, ends, contradicted = self.versions[key].version, [], False
        own_start = self.starts.get(key)
        successors: dict[str, str] = {}
        for row in self.about(doc_id, StatementKind.SUPERSEDES):
            if row.version != number or row.source_key is None:
                continue
            if own_start is None or row.dated != own_start[0]:
                contradicted = True
                self.note(FindingCode.SUPERSESSION_DATE_MISMATCH, doc_id, key, row.where)
            elif row.source_key == key or not self.usable(row.source_key):
                contradicted = True
                self.note(FindingCode.SUCCESSOR_START_NOT_CONFIRMED, doc_id, key, row.where)
            else:
                successors.setdefault(
                    row.source_key,
                    f"{row.where}, Document Control 'Supersedes' row: {row.text}",
                )
        if len({self.starts[s][0] for s in successors}) > 1:
            contradicted = True
            self.claim(doc_id, key, f"conflicting successors: {sorted(successors)}")
        elif successors and not contradicted:
            successor = min(successors)
            start, evidence = self.starts[successor]
            assert own_start is not None
            if Evidence.PROVISIONAL in (evidence, own_start[1]):
                evidence = Evidence.PROVISIONAL
            basis = successors[successor]
            ends.append(
                ValidityEnd(
                    fact_id=f"end:{key}:{successor}",
                    known_at=BASELINE,
                    basis=basis,
                    version_key=key,
                    cause=EndCause.SUPERSEDED,
                    ends_on=start,
                    successor_key=successor,
                    evidence=evidence,
                )
            )
        for index, row in enumerate(
            self.about(doc_id, StatementKind.EXPIRES, StatementKind.RETIRES)
        ):
            if row.version not in (None, number):
                continue
            assert row.dated is not None
            expires = row.kind is StatementKind.EXPIRES
            ends.append(
                ValidityEnd(
                    fact_id=f"end:{key}:stated{index}",
                    known_at=BASELINE,
                    basis=f"{row.where}: {row.text[:200]}",
                    version_key=key,
                    cause=EndCause.EXPIRED if expires else EndCause.RETIRED,
                    ends_on=first_day_not_in_force(row.dated) if expires else row.dated,
                )
            )
        return ends, contradicted

    def blockers(self, doc_id: str) -> list[str]:
        """What could hide evidence about this document."""
        blockers = list(self.unread)
        blockers += [
            f"unidentified file of this family {f.path}"
            for f in self.inventory.files
            if f.doc_id_candidate == doc_id
            and f.version_key is None  # a collision copy is identified, and blocked on its own
            and f.identity_status is not IdentityStatus.RESOLVED
        ]
        held = {str(self.versions[k].version) for k in self.families[doc_id]}
        blockers += [
            f"registry row for version {value!r} has no catalog version"
            for value in sorted(set(self.inventory.registry_versions.get(doc_id, ())) - held)
        ]
        return blockers

    def end(self, doc_id: str, key: str, replaced: tuple[date, str, str] | None | str) -> None:
        keys = self.families[doc_id]
        later = keys[keys.index(key) + 1 :]
        ends, contradicted = self.stated_ends(doc_id, key)
        if not later and isinstance(replaced, tuple):
            start, successor, where = replaced
            evidence = self.starts[successor][1]
            ends.append(
                ValidityEnd(
                    fact_id=f"end:{key}:{successor}:replaces",
                    known_at=BASELINE,
                    basis=f"{where}, Document Control 'Replaces' row; {successor} starts {start}",
                    version_key=key,
                    cause=EndCause.SUPERSEDED,
                    ends_on=start,
                    successor_key=successor,
                    evidence=evidence,
                )
            )
        where_claimed = [*self.claims.get(doc_id, ()), *self.version_claims.get(key, ())]
        claimed = bool(where_claimed)
        if ends and not claimed and not contradicted:
            self.facts.extend(ends)
            for fact in ends:
                code = (
                    FindingCode.REPLACED_BY
                    if fact.fact_id.endswith(":replaces")
                    else FindingCode.SUPERSEDED_BY
                    if fact.cause is EndCause.SUPERSEDED
                    else FindingCode.EXPIRY_STATED
                    if fact.cause is EndCause.EXPIRED
                    else FindingCode.RETIREMENT_STATED
                )
                self.note(code, doc_id, key, fact.basis)
            return
        blockers = self.blockers(doc_id)
        if claimed:
            blockers.append(f"unresolved end statement in {', '.join(where_claimed)}")
        if contradicted:
            blockers.append("a supersession statement contradicts the dates")
        if not ends and self.versions[key].registry_status == "superseded" and later:
            if self.infer(doc_id, key, later, blockers, replaced):
                return
        elif not ends and not later and replaced is None:
            if self.open(doc_id, key, blockers):
                return
        else:
            if later:
                blockers.append("a later version exists and nothing establishes this one's end")
            if replaced is not None:
                blockers.append(replaced if isinstance(replaced, str) else "replaced")
        self.note(FindingCode.OPEN_END_WITHHELD, doc_id, key, "; ".join(blockers))
        self.note(FindingCode.END_UNKNOWN, doc_id, key, "no end or open end")

    def infer(
        self,
        doc_id: str,
        key: str,
        later: Sequence[str],
        blockers: list[str],
        replaced: tuple[date, str, str] | None | str,
    ) -> bool:
        item, successor = self.versions[key], later[0]
        following = self.versions[successor]
        reasons = list(blockers)
        if key not in self.starts:
            reasons.append("its own start is not known")
        if not self.usable(successor):
            reasons.append(f"{successor} has no known start or is in identity collision")
        if item.identity is VersionIdentityState.COLLISION:
            reasons.append("identity collision")
        if item.title is None or item.title != following.title:
            reasons.append(f"{successor} does not have the same title")
        if item.document_type is None or item.document_type != following.document_type:
            reasons.append(f"{successor} is not the same type of document")
        if key in self.starts and any(
            self.starts[k][0] <= self.starts[key][0] for k in later if k in self.starts
        ):
            reasons.append("a later version does not start later")
        if isinstance(replaced, tuple) and successor in self.starts:
            if replaced[0] < self.starts[successor][0]:
                reasons.append("the document was replaced before the next version started")
        elif isinstance(replaced, str):
            reasons.append(replaced)
        if reasons:
            self.note(FindingCode.INFERENCE_REFUSED, doc_id, key, "; ".join(reasons))
            blockers[:] = reasons
            return False
        start, confidence = self.starts[successor]
        basis = (
            f"inferred: the registry marks {key} superseded; {successor} (same document ID, type "
            f"and title) is the next version and is effective {start} ({confidence.value}); no "
            "contradicting statement, file or registry row"
        )
        self.facts.append(
            ValidityEnd(
                fact_id=f"end:{key}:{successor}:inferred",
                known_at=BASELINE,
                basis=basis,
                version_key=key,
                cause=EndCause.SUPERSEDED,
                ends_on=start,
                successor_key=successor,
                evidence=Evidence.PROVISIONAL,
            )
        )
        self.note(FindingCode.END_INFERRED, doc_id, key, basis)
        return True

    def open(self, doc_id: str, key: str, blockers: list[str]) -> bool:
        item = self.versions[key]
        status = item.registry_status or item.status
        if item.identity is VersionIdentityState.COLLISION:
            blockers.append("identity collision")
        if key not in self.starts:
            blockers.append("start not established")
        stamped = [
            s.where
            for s in self.about(doc_id, StatementKind.MARKED)
            if s.version in (None, item.version)
        ]
        if stamped:
            blockers.append(f"stamped as not to be used: {stamped[0]}")
        if status not in _OPEN_STATUSES:
            blockers.append(f"status is {status or 'not stated'}, not active or final")
        if blockers:
            return False
        confirmed = item.status_confirmation is Confirmation.CONFIRMED
        dismissed = sum(
            f.code is FindingCode.STATEMENT_DISMISSED and f.doc_id == doc_id for f in self.findings
        )
        detail = (
            f"no unresolved successor or end evidence: {len(self.inventory.files)} files "
            f"examined, {dismissed} statements dismissed; "
            + (
                f"registry and document both say {status}"
                if confirmed
                else f"status {status} is not confirmed by both registry and document"
            )
        )
        self.facts.append(
            OpenEnd(
                fact_id=f"open:{key}",
                known_at=BASELINE,
                basis=detail,
                version_key=key,
                evidence=Evidence.ESTABLISHED if confirmed else Evidence.PROVISIONAL,
            )
        )
        self.note(FindingCode.OPEN_END_ESTABLISHED, doc_id, key, detail)
        return True
