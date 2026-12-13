"""Deterministic scoring of one answer.

Code decides only what it can prove: refusal, date, citation identity, verbatim quotes, references
and tool use. Whether an answered question is *right*, and whether a quote *supports* it, needs a
person: such answers are ``unverified`` until a verdict is supplied. ``key_facts`` only hints at
it for the reviewer.
"""

import re
from collections.abc import Mapping
from contextlib import suppress
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from app.evaluation.gold import AnswerKey
from app.evaluation.records import RunRecord, RunStatus, Usage, answer_digest
from app.retrieval.canonical import CanonicalSource, resolve_chunk
from app.retrieval.models import CandidateChunk, CandidateSource, DropReason
from app.schemas.answer import AnswerResponse, Citation, ToolName
from app.storage.catalog_models import version_key

Verdicts = Mapping[tuple[str, str], str]  # (question id, answer digest) -> correct | incorrect


class Outcome(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNVERIFIED = "unverified"  # answered; no rule or person has judged it
    CORRECT_REFUSAL = "correct_refusal"
    INCORRECT_REFUSAL = "incorrect_refusal"
    EXECUTION_ERROR = "execution_error"
    NOT_RUN = "not_run"


class CitationStatus(StrEnum):
    VERIFIED = "verified"  # verbatim in the cited version's quotable text
    QUOTE_NOT_FOUND = "quote_not_found"
    NOT_QUOTABLE = "not_quotable"  # only in text that may not be quoted (unverified OCR)
    UNKNOWN_VERSION = "unknown_version"
    UNVERIFIABLE = "unverifiable"  # no source text was available to check against


class Score(BaseModel):
    """``None`` means not measured, never passed or failed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    qtype: str
    split: str
    requires: tuple[str, ...]
    outcome: Outcome
    outcome_basis: Literal["rule", "human"] | None = None
    reason: str | None = None
    refusal_expected: bool
    refused: bool | None = None
    as_of_correct: bool | None = None
    citation_statuses: tuple[CitationStatus, ...] | None = None
    cited_versions: int | None = None
    cited_versions_matched: int | None = None  # same document and version as a gold citation
    gold_versions: int | None = None
    version_confusions: int | None = None  # right document, wrong version
    quotes_overlapping: int | None = None  # contains, or is contained in, a gold quote
    semantic_support: Literal["not_assessed"] = "not_assessed"
    reg_refs_match: bool | None = None
    tool_expected: str | None = None
    tool_used: bool | None = None
    key_facts: Literal["all_present", "missing", "none_to_check"] | None = None
    answer_digest: str | None = None
    citation_keys: tuple[str, ...] | None = None
    latency_ms: float | None = None
    usage: Usage | None = None


def verify_citation(citation: Citation, source: CanonicalSource | None) -> CitationStatus:
    if source is None:
        return CitationStatus.UNVERIFIABLE
    key = version_key(citation.doc_id, citation.version)
    found = resolve_chunk(
        source,
        chunk_id="citation",
        version_key_value=key,
        text=citation.quote,
        score=0.0,
        origin=CandidateSource.VECTOR,
    )
    if isinstance(found, CandidateChunk):
        return CitationStatus.VERIFIED if found.quotable else CitationStatus.NOT_QUOTABLE
    if found.reason is DropReason.TEXT_NOT_CANONICAL:
        return CitationStatus.QUOTE_NOT_FOUND
    return CitationStatus.UNKNOWN_VERSION


# --- key facts ----------------------------------------------------------------------------------

_MONTHS: Final = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_UNITS: Final = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS: Final = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
# Identifiers and references hold digits that are not facts of the answer.
_IDENTIFIERS: Final = re.compile(
    r"\bHL-\d{4}-\d{6}\b|\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b|\b12 CFR [\d.]+(?:\([0-9a-z]+\))*"
    r"|\b(?:[Vv]ersion |v)\d+\b"
)
_ISO_DATE: Final = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_LONG_DATE: Final = re.compile(rf"\b({'|'.join(_MONTHS)}) (\d{{1,2}}), (\d{{4}})\b", re.IGNORECASE)
_MONEY: Final = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
_NUMBER: Final = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:st|nd|rd|th)?(?!\w)")
_WORD_NUMBER: Final = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:-({'|'.join(_UNITS[1:10])}))?|({'|'.join(_UNITS)}))\b",
    re.IGNORECASE,
)


def _plain(number: str) -> str:
    value = format(Decimal(number.replace(",", "")), "f")
    return value.rstrip("0").rstrip(".") if "." in value else value


def key_facts(text: str) -> set[str]:
    """Dates, amounts and counts in one comparable form (number words become digits)."""
    facts: set[str] = set()

    def take_date(year: str, month: int, day: str) -> str:
        with suppress(ValueError):  # not a real date: say nothing about it
            facts.add(date(int(year), month, int(day)).isoformat())
        return " "

    text = _IDENTIFIERS.sub(" ", text)
    text = _ISO_DATE.sub(lambda m: take_date(m[1], int(m[2]), m[3]), text)
    text = _LONG_DATE.sub(lambda m: take_date(m[3], _MONTHS.index(m[1].lower()) + 1, m[2]), text)
    facts.update(f"${_plain(amount)}" for amount in _MONEY.findall(text))
    text = _MONEY.sub(" ", text)
    facts.update(_plain(number) for number in _NUMBER.findall(text))
    for tens, unit, small in _WORD_NUMBER.findall(text):
        if small:
            facts.add(str(_UNITS.index(small.lower())))
        else:
            value = (_TENS.index(tens.lower()) + 2) * 10
            facts.add(str(value + (_UNITS.index(unit.lower()) if unit else 0)))
    return facts


# --- one question -------------------------------------------------------------------------------


def _squash(text: str) -> str:
    return " ".join(text.split()).casefold()


def _reference(text: str) -> str:
    """The question file writes ``1005.11(c)``; the application writes ``12 CFR 1005.11(c)``."""
    return _squash(text).removeprefix("12 cfr ")


def _expected_tool(key: AnswerKey) -> str | None:
    if "database" in key.requires:
        return ToolName.CASE_DATABASE.value
    if key.qtype == "deadline_calc":
        return ToolName.DEADLINE_CALCULATOR.value
    return None


def _outcome(
    record: RunRecord, key: AnswerKey, verdicts: Verdicts
) -> tuple[Outcome, Literal["rule", "human"] | None]:
    if record.status is RunStatus.NOT_RUN:
        return Outcome.NOT_RUN, None
    if record.status is RunStatus.EXECUTION_ERROR:
        return Outcome.EXECUTION_ERROR, None
    unanswerable = key.qtype == "unanswerable"
    if record.status is RunStatus.REFUSED:
        return (Outcome.CORRECT_REFUSAL if unanswerable else Outcome.INCORRECT_REFUSAL), "rule"
    if unanswerable:
        return Outcome.INCORRECT, "rule"
    assert record.response is not None
    verdict = verdicts.get((key.id, answer_digest(record.response.answer)))
    if verdict is None:
        return Outcome.UNVERIFIED, None
    return Outcome(verdict), "human"


def _measure(
    response: AnswerResponse, key: AnswerKey, as_of: str, source: CanonicalSource | None
) -> dict[str, object]:
    cited = {(c.doc_id, c.version) for c in response.citations}
    gold = {(c.doc_id, c.version) for c in key.citations}
    gold_documents = {doc_id for doc_id, _ in gold}
    overlapping = sum(
        any(
            (c.doc_id, c.version) == (g.doc_id, g.version)
            and (_squash(c.quote) in _squash(g.quote) or _squash(g.quote) in _squash(c.quote))
            for g in key.citations
        )
        for c in response.citations
    )
    references = {_reference(r) for r in response.reg_refs}
    expected_references = {_reference(r) for r in key.reg_refs}
    tool = _expected_tool(key)
    wanted = key_facts(key.answer)
    if response.refused:
        facts = None
    elif not wanted:
        facts = "none_to_check"
    else:
        facts = "all_present" if wanted <= key_facts(response.answer) else "missing"
    return {
        "refused": response.refused,
        "as_of_correct": response.as_of is not None and response.as_of.isoformat() == as_of,
        "citation_statuses": tuple(verify_citation(c, source) for c in response.citations),
        "cited_versions": len(cited),
        "cited_versions_matched": len(cited & gold),
        "gold_versions": len(gold),
        "version_confusions": sum(
            doc in gold_documents and (doc, v) not in gold for doc, v in cited
        ),
        "quotes_overlapping": overlapping,
        "reg_refs_match": references == expected_references
        if references or expected_references
        else None,
        "tool_used": None if tool is None else any(t.tool == tool for t in response.tool_evidence),
        "key_facts": facts,
        "answer_digest": answer_digest(response.answer),
        "citation_keys": tuple(sorted(version_key(doc, v) for doc, v in cited)),
    }


def score_record(
    record: RunRecord,
    key: AnswerKey,
    *,
    as_of: str,
    split: str,
    source: CanonicalSource | None,
    verdicts: Verdicts | None = None,
) -> Score:
    outcome, basis = _outcome(record, key, verdicts or {})
    measured = (
        _measure(record.response, key, as_of, source)
        if record.status in (RunStatus.ANSWERED, RunStatus.REFUSED) and record.response
        else {}
    )
    return Score.model_validate(
        {
            "id": key.id,
            "qtype": key.qtype,
            "split": split,
            "requires": key.requires,
            "outcome": outcome,
            "outcome_basis": basis,
            "reason": record.reason,
            "refusal_expected": key.qtype == "unanswerable",
            "tool_expected": _expected_tool(key),
            "latency_ms": record.latency_ms,
            "usage": record.usage,
            **measured,
        }
    )
