"""Baseline lifecycle facts for one document family, from catalog evidence (pilot: CPS-SOP-211).

``read_family_inventory`` reads the version catalog; ``derive_family_facts`` is pure and turns
that evidence into the lifecycle facts ``app.lifecycle.eligibility`` understands. Nothing is
written anywhere, and nothing is guessed: where evidence is unclear no fact is produced, so the
version is unknown, which eligibility never treats as eligible. Findings say why.

Rules of this pilot:

- **Start**: only when the registry and the document agree on the effective date.
- **Supersession**: only a "Supersedes" row in the successor's Document Control table of the form
  ``<DOC-ID> v<N>[.0] dated YYYY-MM-DD``, whose date equals the predecessor's start, with the
  successor's start established. The predecessor ends on the successor's start.
- **Never used**: version numbers, status labels, "Replaces" rows, file modification dates.
- **Other end statements** anywhere in the baseline that name the document (or, inside the
  family's own files, "this procedure", page headers and end-date rows) are unresolved and leave
  every version's end unknown. Two narrow exceptions are dismissed and recorded: a negated verb
  ("does not replace"), and a plain transitive verb whose object is stated after it and is not
  this document ("retire outdated wiki references").
- **Open end** (no end known at the baseline): only when the registry and the document both say
  active, every other version has a stated end, and the whole inventory holds no unresolved
  statement, unresolved or unread file, or registry row without a version.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Final

from app.ingestion.models import BlockKind, ParsedDocument, TextBlock
from app.lifecycle.facts import (
    BASELINE,
    EndCause,
    IdentityAssessed,
    LifecycleFact,
    OpenEnd,
    SourceAttached,
    ValidityEnd,
    ValidityStart,
    VersionRecorded,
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

_END_WORD: Final = re.compile(
    r"\b(supersede[sd]?|superseding|supersession|replace[sd]?|replacing|retire[sd]?|retiring|"
    r"retirement|withdraw[sn]?|withdrawal|rescind(?:s|ed)?|revoke[sd]?|obsolete[sd]?|"
    r"discontinue[sd]?|cease[sd]?|expire[sd]?|expiry|expiration|sunset|no longer|end date|"
    r"effective to)\b",
    re.IGNORECASE,
)
_PLAIN_TRANSITIVE: Final = frozenset(
    {"supersede", "replace", "retire", "withdraw", "rescind", "revoke"}
)
# Words that may follow a verb without naming its object, or that may point back at the document.
_NOT_AN_OBJECT: Final = frozenset(
    {
        "on",
        "in",
        "as",
        "at",
        "by",
        "from",
        "after",
        "before",
        "when",
        "once",
        "until",
        "upon",
        "effective",
        "with",
        "it",
        "this",
        "that",
        "them",
        "these",
        "those",
        "and",
        "or",
    }
)
_NEGATION: Final = re.compile(r"\bnot\s+(?:be\s+|been\s+)?$", re.IGNORECASE)
_SENTENCE_BREAK: Final = re.compile(r"(?<=[.!?])\s+|\n")
_SELF_REFERENCE: Final = re.compile(
    r"\bthis\s+(?:procedure|document|policy|standard|version)\b", re.IGNORECASE
)
_SUPERSEDES_VALUE: Final = re.compile(
    r"(?P<doc>[A-Z][A-Za-z0-9-]*) v(?P<version>\d+)(?:\.0)? dated (?P<date>\d{4}-\d{2}-\d{2})"
)
_CONTROL_SECTION: Final = "Document Control"


class BaselineEvidenceError(ValueError):
    """The evidence cannot be used for a baseline derivation at all."""


class FindingCode(StrEnum):
    START_ESTABLISHED = "start_established"
    START_NOT_CONFIRMED = "start_not_confirmed"
    SUPERSEDED_BY = "superseded_by"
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


@dataclass(frozen=True, slots=True)
class VersionEvidence:
    version: int
    identity: VersionIdentityState
    effective_date: date | None
    effective_date_confirmation: Confirmation
    status: str | None
    status_confirmation: Confirmation


@dataclass(frozen=True, slots=True)
class InventoryFile:
    """One file of the baseline, of this family or not."""

    path: str
    document: ParsedDocument | None  # None: no text was read
    version_key: str | None  # the resolved version the file holds, if any
    identity_status: IdentityStatus | None
    doc_id_candidate: str | None


@dataclass(frozen=True, slots=True)
class FamilyInventory:
    doc_id: str
    versions: tuple[VersionEvidence, ...]
    files: tuple[InventoryFile, ...]  # every baseline file
    registry_versions: tuple[str, ...]  # version values of the registry rows naming the document


@dataclass(frozen=True, slots=True)
class FamilyFacts:
    facts: tuple[LifecycleFact, ...]
    findings: tuple[Finding, ...]


def read_family_inventory(catalog: VersionCatalog, doc_id: str) -> FamilyInventory:
    """Read the baseline evidence for one family. The catalog is only queried.

    Only what the baseline event recorded is read, so in a release state the later versions,
    files and path replacements do not change the baseline facts.
    """
    baseline = [e.event_id for e in catalog.events() if e.kind is EventKind.BASELINE_SNAPSHOT]
    if len(baseline) != 1:
        raise BaselineEvidenceError("the catalog does not hold exactly one baseline")
    versions = []
    for stored in (v for v in catalog.versions(doc_id) if v.first_event_id == baseline[0]):
        fields = {f.field: f for f in stored.record.fields}
        effective, status = fields[CatalogField.EFFECTIVE_DATE], fields[CatalogField.STATUS]
        versions.append(
            VersionEvidence(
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
            )
        )
    mappings = {m.file_id: m for m in catalog.mappings() if m.opened_by_event == baseline[0]}
    documents: dict[int, ParsedDocument] = {}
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
    registry = tuple(
        row.record.version
        for row in catalog.registry_rows()
        if row.event_id == baseline[0] and row.record.doc_id == doc_id
    )
    return FamilyInventory(doc_id, tuple(versions), tuple(files), registry)


def derive_family_facts(inventory: FamilyInventory) -> FamilyFacts:
    if not inventory.versions:
        raise BaselineEvidenceError(f"the baseline holds no version of {inventory.doc_id}")
    doc_id = inventory.doc_id
    versions = {version_key(doc_id, v.version): v for v in inventory.versions}
    facts: list[LifecycleFact] = []
    findings: list[Finding] = []
    starts = _establish_identity_and_starts(inventory, versions, facts, findings)

    supersessions, claims = _read_statements(inventory, versions, findings)
    ended: set[str] = set()
    for successor, predecessor, dated, where in supersessions:
        if successor not in starts:
            findings.append(Finding(FindingCode.SUCCESSOR_START_NOT_CONFIRMED, predecessor, where))
        elif starts.get(predecessor) != dated:
            findings.append(Finding(FindingCode.SUPERSESSION_DATE_MISMATCH, predecessor, where))
        elif not claims:
            ended.add(predecessor)
            facts.append(
                ValidityEnd(
                    fact_id=f"end:{predecessor}:{successor}",
                    known_at=BASELINE,
                    basis=where,
                    version_key=predecessor,
                    cause=EndCause.SUPERSEDED,
                    ends_on=starts[successor],
                    successor_key=successor,
                )
            )
            findings.append(Finding(FindingCode.SUPERSEDED_BY, predecessor, where))

    for key, evidence in versions.items():
        if key in ended:
            continue
        blockers = _open_end_blockers(inventory, key, evidence, versions, starts, ended, claims)
        if blockers:
            findings.append(Finding(FindingCode.OPEN_END_WITHHELD, key, "; ".join(blockers)))
            findings.append(Finding(FindingCode.END_UNKNOWN, key, "no end or open end"))
            continue
        dismissed = sum(f.code is FindingCode.STATEMENT_DISMISSED for f in findings)
        detail = (
            f"no unresolved successor or end evidence: {len(inventory.files)} files examined, "
            f"{dismissed} statements dismissed; registry and document both say active; every "
            "other version has a stated end"
        )
        facts.append(
            OpenEnd(fact_id=f"open:{key}", known_at=BASELINE, basis=detail, version_key=key)
        )
        findings.append(Finding(FindingCode.OPEN_END_ESTABLISHED, key, detail))
    return FamilyFacts(tuple(facts), tuple(findings))


def _establish_identity_and_starts(
    inventory: FamilyInventory,
    versions: dict[str, VersionEvidence],
    facts: list[LifecycleFact],
    findings: list[Finding],
) -> dict[str, date]:
    starts: dict[str, date] = {}
    for key, evidence in versions.items():
        facts.append(
            VersionRecorded(
                fact_id=f"recorded:{key}",
                known_at=BASELINE,
                basis="baseline catalog",
                doc_id=inventory.doc_id,
                version=evidence.version,
            )
        )
        facts.append(
            IdentityAssessed(
                fact_id=f"identity:{key}",
                known_at=BASELINE,
                basis="baseline catalog",
                version_key=key,
                state=evidence.identity,
            )
        )
        facts.extend(
            SourceAttached(
                fact_id=f"source:{key}:{item.path}",
                known_at=BASELINE,
                basis="baseline catalog",
                version_key=key,
                source_id=item.path,
            )
            for item in inventory.files
            if item.version_key == key
        )
        start = evidence.effective_date
        if start is None or evidence.effective_date_confirmation is not Confirmation.CONFIRMED:
            findings.append(
                Finding(
                    FindingCode.START_NOT_CONFIRMED,
                    key,
                    f"effective date is {evidence.effective_date_confirmation.value}",
                )
            )
            continue
        starts[key] = start
        basis = f"registry and document agree on effective date {start}"
        facts.append(
            ValidityStart(
                fact_id=f"start:{key}",
                known_at=BASELINE,
                basis=basis,
                version_key=key,
                valid_from=start,
            )
        )
        findings.append(Finding(FindingCode.START_ESTABLISHED, key, basis))
    return starts


def _read_statements(
    inventory: FamilyInventory,
    versions: dict[str, VersionEvidence],
    findings: list[Finding],
) -> tuple[list[tuple[str, str, date, str]], list[str]]:
    """Supported supersessions ``(successor, predecessor, dated, where)`` and unresolved claims."""
    doc_id = inventory.doc_id
    named = re.compile(rf"(?<![A-Za-z0-9-]){re.escape(doc_id)}(?![0-9]|-[0-9A-Za-z])")
    supersessions: list[tuple[str, str, date, str]] = []
    claims: list[str] = []

    def claim(where: str, text: str) -> None:
        claims.append(where)
        findings.append(
            Finding(FindingCode.UNRESOLVED_END_STATEMENT, None, f"{where}: {text[:200]}")
        )

    for item in inventory.files:
        document = item.document
        if document is None:
            continue
        family = item.version_key in versions or item.doc_id_candidate == doc_id
        for header in document.headers:
            if _END_WORD.search(header.value) and (family or named.search(header.value)):
                claim(f"{item.path} ({header.name})", header.value)
        for block in document.blocks:
            where = f"{item.path} block {block.locator.block_index}"
            if family and _is_control_row(block):
                label, value = block.cells[0].text.strip(), block.cells[1].text.strip()
                if label == "Supersedes":
                    match = _SUPERSEDES_VALUE.fullmatch(value)
                    if match and match["doc"] == doc_id and item.version_key in versions:
                        target = version_key(doc_id, int(match["version"]))
                        if target in versions and target != item.version_key:
                            supersessions.append(
                                (
                                    item.version_key,
                                    target,
                                    date.fromisoformat(match["date"]),
                                    f"{where}, Document Control 'Supersedes' row: {value}",
                                )
                            )
                            continue
                elif label != "Replaces" and _END_WORD.search(label) and value:
                    claim(where, block.text)
                    continue
            for sentence in _sentences(block.text):
                if not _END_WORD.search(sentence):
                    continue
                if not (named.search(sentence) or (family and _SELF_REFERENCE.search(sentence))):
                    continue
                rule = _dismissal(sentence, named)
                if rule is None:
                    claim(where, sentence)
                else:
                    findings.append(
                        Finding(
                            FindingCode.STATEMENT_DISMISSED,
                            None,
                            f"{where} ({rule}): {sentence[:200]}",
                        )
                    )
    return supersessions, claims


def _is_control_row(block: TextBlock) -> bool:
    path = block.locator.section_path
    return (
        block.kind is BlockKind.TABLE_ROW
        and len(block.cells) == 2
        and bool(path)
        and path[-1] == _CONTROL_SECTION
    )


def _sentences(text: str) -> Iterator[str]:
    yield from (s for s in _SENTENCE_BREAK.split(text) if s)


def _dismissal(sentence: str, named: re.Pattern[str]) -> str | None:
    """Why a sentence does not end this document, or ``None`` when it may."""
    mentions = [m.start() for m in named.finditer(sentence)]
    reasons = set()
    for word in _END_WORD.finditer(sentence):
        if _NEGATION.search(sentence[: word.start()]):
            reasons.add("negated")
            continue
        following = re.match(r"\s+([A-Za-z]+)", sentence[word.end() :])
        if (
            word[0].lower() in _PLAIN_TRANSITIVE
            and mentions
            and word.start() > max(mentions)
            and following
            and following[1].lower() not in _NOT_AN_OBJECT
        ):
            reasons.add("object is something else")
            continue
        return None
    return ", ".join(sorted(reasons))


def _open_end_blockers(
    inventory: FamilyInventory,
    key: str,
    evidence: VersionEvidence,
    versions: dict[str, VersionEvidence],
    starts: dict[str, date],
    ended: set[str],
    claims: list[str],
) -> list[str]:
    """Everything that stops this version's end being called open."""
    blockers: list[str] = []
    if evidence.identity is VersionIdentityState.COLLISION:
        blockers.append("identity collision")
    if key not in starts:
        blockers.append("start not established")
    if evidence.status != "active" or evidence.status_confirmation is not Confirmation.CONFIRMED:
        blockers.append("registry and document do not both say active")
    unended = sorted(other for other in versions if other != key and other not in ended)
    if unended:
        blockers.append(f"no stated end for {', '.join(unended)}")
    if claims:
        blockers.append(f"unresolved end statement in {', '.join(claims)}")
    for item in inventory.files:
        if item.document is None:
            blockers.append(f"unread file {item.path}")
        elif (
            item.doc_id_candidate == inventory.doc_id
            and item.identity_status is not IdentityStatus.RESOLVED
        ):
            blockers.append(f"unresolved file of this family {item.path}")
    known = {str(v.version) for v in versions.values()}
    blockers.extend(
        f"registry row for version {value!r} has no catalog version"
        for value in sorted(set(inventory.registry_versions) - known)
    )
    return blockers
