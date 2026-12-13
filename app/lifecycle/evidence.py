"""What baseline documents say about endings: supersession, replacement, expiry and withdrawal.

``read_statements`` turns text into typed statements and decides nothing about dates of validity.
It reads only two kinds of thing as *evidence*, both from a resolved version's own quotable text:

- a "Supersedes" (or "Superseded Version") or "Replaces" row of its Document Control table;
- a sentence giving an unambiguous ending date: "remains in effect through <date>" about itself,
  or "... is withdrawn/retired/rescinded effective <date>".

Anything else that may end a document -- an end verb aimed at it, an ending with no usable date,
a marker in a page header -- is a *claim*, which leaves that document's ends unresolved. Talk that
merely uses an end word near a document ID (a customer withdrawing a claim, "does not replace",
"until superseded") is recorded as dismissed and changes nothing.
"""

import re
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from typing import Final

from app.ingestion.models import QUOTABLE, BlockKind, ParsedDocument, TextBlock
from app.storage.catalog_models import IdentityStatus


@dataclass(frozen=True, slots=True)
class InventoryFile:
    """One file of the baseline."""

    path: str
    document: ParsedDocument | None  # None: no text was read
    version_key: str | None  # the resolved version the file holds, if any
    identity_status: IdentityStatus | None
    doc_id_candidate: str | None


class StatementKind(StrEnum):
    SUPERSEDES = "supersedes"  # a version names an earlier version, with that version's date
    REPLACES = "replaces"  # a document names another document it replaces
    EXPIRES = "expires"  # an inclusive last day in force
    RETIRES = "retires"  # the first day no longer in force
    CLAIM = "claim"  # an ending that cannot be dated or verified: fails closed
    MARKED = "marked"  # a "do not use" stamp: that version is never assumed still in force
    DISMISSED = "dismissed"


@dataclass(frozen=True, slots=True)
class Statement:
    kind: StatementKind
    targets: tuple[str, ...]  # document IDs the statement is about
    where: str
    text: str
    source_key: str | None = None  # the resolved version that says it
    version: int | None = None  # the version number meant; None for the whole document
    dated: date | None = None
    reason: str = ""


_END_WORD: Final = re.compile(
    r"\b(supersede[sd]?|superseding|supersession|replace[sd]?|replacing|retire[sd]?|retiring|"
    r"retirement|withdraw[sn]?|withdrawal|rescind(?:s|ed)?|revoke[sd]?|obsolete[sd]?|"
    r"discontinue[sd]?|cease[sd]?|expire[sd]?|expiry|expiration|sunset|no longer|end date|"
    r"effective to)\b",
    re.IGNORECASE,
)
_PAGE_FURNITURE: Final = frozenset({"page_header", "page_footer"})
# Words that say a document has ended. A title such as "Customer Withdrawal of a Claim" is not one.
_PAGE_ENDED: Final = re.compile(
    r"\b(?:superseded|obsolete|retired|withdrawn|rescinded|revoked|expired)\b", re.IGNORECASE
)
# A filing stamp: that copy is not to be used, which says nothing about when it stopped applying.
_PAGE_STAMP: Final = re.compile(r"\bdo not use\b", re.IGNORECASE)
_SENTENCE_BREAK: Final = re.compile(r"(?<=[.!?])\s+|\n")
_NOUN: Final = (
    r"(?:procedure|document|policy|standard|version|memo|memorandum|bulletin|exception|"
    r"extension|page|job aid|guidance|letter)"
)
_SELF_REFERENCE: Final = re.compile(rf"\bthis\s+(?:\w+\s+)?{_NOUN}\b", re.IGNORECASE)
_SELF_START: Final = re.compile(rf"^\W*(?:it\b|this\s+(?:\w+\s+)?{_NOUN}\b)", re.IGNORECASE)
_NEGATION: Final = re.compile(r"\bnot\s+(?:be\s+|been\s+)?$", re.IGNORECASE)
_CONDITION: Final = re.compile(r"\b(?:until|unless)\b[^.;,]{0,40}$", re.IGNORECASE)
_MONTHS: Final = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
_DATE: Final = rf"(?P<date>\d{{4}}-\d{{2}}-\d{{2}}|(?:{_MONTHS}) \d{{1,2}}, \d{{4}})"
_THROUGH: Final = re.compile(rf"\bin (?:effect|force) through {_DATE}", re.IGNORECASE)
_UNTIL: Final = re.compile(
    rf"\b(?:in (?:effect|force)|effective|valid) until {_DATE}", re.IGNORECASE
)
_CONTROL_SECTION: Final = "Document Control"
_EARLIER_VERSION: Final = re.compile(
    r"(?:(?P<doc>[A-Z][A-Za-z0-9-]*?) )?(?:Version |v)(?P<version>\d+)(?:\.0)?,? ?"
    r"(?:effective |dated |\()?(?P<date>\d{4}-\d{2}-\d{2})\)?"
)
_DOCUMENT_ID: Final = re.compile(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+")
_NOTHING: Final = frozenset({"", "new", "new document", "none", "n/a"})


def _a_date(text: str) -> date:
    if text[0].isdigit():
        return date.fromisoformat(text)
    return datetime.strptime(text, "%B %d, %Y").date()


def _named(known: AbstractSet[str]) -> re.Pattern[str]:
    ids = "|".join(sorted(map(re.escape, known), key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9-])({ids})(?![0-9]|-[0-9A-Za-z])")


def read_statements(
    files: Sequence[InventoryFile], known: AbstractSet[str]
) -> tuple[Statement, ...]:
    """Every statement in ``files`` about a document in ``known``, in file order."""
    named = _named(known)
    found: list[Statement] = []
    for item in files:
        if item.document is not None:
            found.extend(_file_statements(item, known, named))
    return tuple(found)


def _file_statements(
    item: InventoryFile, known: AbstractSet[str], named: re.Pattern[str]
) -> Iterator[Statement]:
    assert item.document is not None
    source = item.version_key if item.identity_status is IdentityStatus.RESOLVED else None
    own = item.version_key.partition("@")[0] if item.version_key else item.doc_id_candidate
    own = own if own in known else None
    statements: list[Statement] = []
    number = int(item.version_key.rpartition("@v")[2]) if item.version_key else None
    for header in item.document.headers:
        if header.name not in _PAGE_FURNITURE or own is None:
            continue
        ended = _PAGE_ENDED.search(header.value)
        if ended or _PAGE_STAMP.search(header.value):
            kind = StatementKind.CLAIM if ended else StatementKind.MARKED
            where = f"{item.path} ({header.name})"
            statements.append(
                Statement(kind, (own,), where, header.value, source, number)  # this copy only
            )
    for block in item.document.blocks:
        where = f"{item.path} block {block.locator.block_index}"
        if _is_control_row(block):
            row = _control_statement(block, item, source, own, known, named, where)
            if row is not None:
                statements.append(row)
                continue
        for sentence in _SENTENCE_BREAK.split(block.text):
            if sentence:
                statement = _sentence_statement(sentence, block, source, own, named, where)
                if statement is not None:
                    statements.append(statement)
    yield from _without_corroborations(statements)


def _is_control_row(block: TextBlock) -> bool:
    path = block.locator.section_path
    return (
        block.kind is BlockKind.TABLE_ROW
        and len(block.cells) == 2
        and bool(path)
        and path[-1] == _CONTROL_SECTION
    )


def _unique(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _control_statement(
    block: TextBlock,
    item: InventoryFile,
    source: str | None,
    own: str | None,
    known: AbstractSet[str],
    named: re.Pattern[str],
    where: str,
) -> Statement | None:
    """A lifecycle row of Document Control, or ``None`` for a row to read as ordinary text."""
    label, value = block.cells[0].text.strip(), block.cells[1].text.strip()
    usable = source if block.citation_eligibility in QUOTABLE else None
    about = _unique([*named.findall(value), *([own] if own else [])])
    parsed = _EARLIER_VERSION.fullmatch(value)
    claim = Statement(StatementKind.CLAIM, about, where, block.text, source)
    if label in ("Supersedes", "Superseded Version"):
        if value.casefold() in _NOTHING:
            return Statement(
                StatementKind.DISMISSED, (), where, block.text, reason="no predecessor"
            )
        match = parsed
        target = (match["doc"] or own) if match else None
        if match and target and not usable and target in known:
            # Readable but from a source that cannot be trusted: it concerns that version only.
            return Statement(
                StatementKind.CLAIM,
                (target,),
                where,
                block.text,
                source,
                int(match["version"]),
            )
        if match and target and usable:
            return Statement(
                StatementKind.SUPERSEDES,
                (target,),
                where,
                value,
                usable,
                int(match["version"]),
                date.fromisoformat(match["date"]),
            )
        return claim if about else None
    if label == "Replaces":
        if value.casefold() in _NOTHING:
            return Statement(
                StatementKind.DISMISSED, (), where, block.text, reason="no predecessor"
            )
        if _DOCUMENT_ID.fullmatch(value) and value != own and usable:
            return Statement(StatementKind.REPLACES, (value,), where, value, usable)
        return claim if about else None
    lifecycle_label = _END_WORD.search(label) or (label == "Status" and _END_WORD.search(value))
    if lifecycle_label and value.casefold() not in _NOTHING:
        return claim if own else None
    return None


def _sentence_statement(
    sentence: str,
    block: TextBlock,
    source: str | None,
    own: str | None,
    named: re.Pattern[str],
    where: str,
) -> Statement | None:
    ids = _unique(named.findall(sentence))
    about_self = own is not None and (own in ids or bool(_SELF_REFERENCE.search(sentence)))
    usable = source if block.citation_eligibility in QUOTABLE else None
    dated = _dated_ending(sentence, usable, own, ids, where)
    if dated is not None:
        return dated
    targets = _unique([*ids, *([own] if about_self and own else [])])
    if not targets:
        return None
    if _UNTIL.search(sentence):  # whether that day is included is not said
        return Statement(StatementKind.CLAIM, targets, where, sentence, source)
    words = list(_END_WORD.finditer(sentence))
    if not words:
        return None
    live = []
    reason = "its object is something else, not this document"
    for word in words:
        before = sentence[: word.start()]
        if _NEGATION.search(before):
            reason = "negated"
        elif _CONDITION.search(before):
            reason = "a condition, not an ending"
        else:
            live.append(word)
    ended = tuple(
        target for target in targets if live and _ends(sentence, target, is_own=target == own)
    )
    if ended:
        return Statement(StatementKind.CLAIM, ended, where, sentence, source)
    return Statement(StatementKind.DISMISSED, targets, where, sentence, source, reason=reason)


def _dated_ending(
    sentence: str,
    source: str | None,
    own: str | None,
    ids: tuple[str, ...],
    where: str,
) -> Statement | None:
    if source is None or own is None:
        return None
    number = int(source.rpartition("@v")[2])
    through = _THROUGH.search(sentence)
    if through and set(ids) <= {own} and (_SELF_START.search(sentence) or own in ids):
        return Statement(
            StatementKind.EXPIRES,
            (own,),
            where,
            sentence,
            source,
            number,
            _a_date(through["date"]),
        )
    subject = "|".join([rf"this\s+(?:\w+\s+)?{_NOUN}", *map(re.escape, ids)])
    withdrawn = re.search(
        rf"(?P<subject>{subject})(?:\s+v\d+(?:\.\d+)?)?\s+(?:is|was|has been|will be)\s+"
        rf"(?:hereby\s+)?(?:retired|withdrawn|rescinded|revoked)\s+"
        rf"(?:effective|with effect from)\s+{_DATE}",
        sentence,
        re.IGNORECASE,
    )
    if withdrawn is None:
        return None
    itself = withdrawn["subject"].casefold().startswith("this")
    target = own if itself else withdrawn["subject"]
    return Statement(
        StatementKind.RETIRES,
        (target,),
        where,
        sentence,
        source,
        number if itself else None,
        _a_date(withdrawn["date"]),
    )


def _ends(sentence: str, target: str, *, is_own: bool) -> bool:
    """Whether an end word in ``sentence`` is aimed at ``target``."""
    name = rf"(?<![A-Za-z0-9-]){re.escape(target)}(?![0-9]|-[0-9A-Za-z])"
    version = r"(?:\s+v\d+(?:\.\d+)?)?"
    state = (
        r"(?:superseded|replaced|retired|withdrawn|rescinded|revoked|obsolete|discontinued|expired)"
    )
    verb = (
        r"(?:supersede[sd]?|superseding|replace[sd]?|replacing|retire[sd]?|retiring|withdraw[sn]?|"
        r"withdrawing|rescind(?:s|ed)?|revoke[sd]?|discontinue[sd]?)"
    )
    be = r"(?:is|are|was|were|has been|have been|had been|will be|shall be|be)"
    # An ending may be aimed at a list ("retire JA-1 and JA-2"): each document in it is a target.
    item = rf"(?:the\s+)?(?-i:{_DOCUMENT_ID.pattern}){version}"
    joined = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+)"
    before, after = rf"(?:{item}{joined})*", rf"(?:{joined}{item})*"
    subject = rf"{name}{version}{after}"
    patterns = [
        rf"{subject}\s+{be}\s+(?:now\s+|hereby\s+)?{state}",
        rf"{subject}\s+(?:will\s+|shall\s+)?(?:retires?|expires?|ceases?|sunsets?)\b",
        rf"{name}{version}\b[^.]{{0,60}}\bno longer\b",
        rf"\b{verb}\s+(?:and\s+replaces?\s+)?(?:the\s+)?{before}{name}",
        rf"\b(?:expiry|expiration|retirement|withdrawal|supersession|replacement)\s+of\s+"
        rf"(?:the\s+)?{before}{name}",
        rf"{name}.*\b(?:retire|withdraw|rescind|revoke|replace|supersede|discontinue)\s+"
        r"(?:it|them)\b",
    ]
    if is_own:
        this = rf"\bthis\s+(?:\w+\s+)?{_NOUN}"
        patterns += [
            rf"{this}\s+(?:{be}|will|shall)\s+(?:now\s+|hereby\s+)?(?:{state}|retire|expire|cease)",
            rf"{this}\s+(?:expires?|retires?|ceases?)\b",
            rf"{this}\b[^.]{{0,60}}\bno longer\b",
        ]
    return any(re.search(pattern, sentence, re.IGNORECASE) for pattern in patterns)


def _without_corroborations(statements: list[Statement]) -> Iterator[Statement]:
    """A file's own "Replaces X." sentence repeats its row; it is not a second, unverified claim."""
    stated = {
        target
        for s in statements
        if s.kind in (StatementKind.SUPERSEDES, StatementKind.REPLACES)
        for target in s.targets
    }
    for statement in statements:
        repeats = (
            statement.kind is StatementKind.CLAIM
            and statement.source_key is not None
            and set(statement.targets) <= stated
            and re.search(r"\b(?:replaces|supersedes)\b", statement.text, re.IGNORECASE)
        )
        if not repeats:
            yield statement
