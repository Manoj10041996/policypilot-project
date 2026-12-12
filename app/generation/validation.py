"""Check selected spans before anything is shown (Phase 6).

A span is kept only if its text is verbatim where it says it is, it is about what was asked
(``app.generation.relevance``) and, for a "how long" question, it states a period at all. A
matching number or date is never taken as support: the right number can belong to a different
duty. Eligibility on the date was applied before the span was
built, so nothing ineligible is ever offered.

Conflicts are found by code over every eligible passage, offered or not, so neither the model's
choice nor the prompt limit can hide a disagreement.
"""

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Final

from app.generation.relevance import addresses, topics
from app.generation.spans import EvidenceSpan, SpanSource
from app.retrieval.canonical import CanonicalSource


class Rejection(StrEnum):
    NOT_VERBATIM = "not_verbatim"
    DIFFERENT_OBLIGATION = "different_obligation"
    NO_PERIOD_STATED = "no_period_stated"


_NUMBER_WORDS: Final = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "twenty": 20,
    "thirty": 30,
    "forty-five": 45,
    "sixty": 60,
    "ninety": 90,
    "first": 1,
    "second": 2,
    "third": 3,
    "fifth": 5,
    "seventh": 7,
    "tenth": 10,
}
_ASKS_FOR_A_PERIOD: Final = re.compile(
    r"\bhow (?:many (?:business |calendar )?days|long|soon)\b|\bby when\b|\btime limit\b",
    re.IGNORECASE,
)
_UNCOUNTED_PERIOD: Final = re.compile(r"\b(?:same (?:business )?day|immediately)\b", re.IGNORECASE)
_PERIOD: Final = re.compile(
    rf"\b(\d+|{'|'.join(_NUMBER_WORDS)})(?:st|nd|rd|th)?\s+(?:complete\s+)?"
    r"(business\s+day|calendar\s+day|day|billing\s+cycle)s?\b",
    re.IGNORECASE,
)


def quantities(text: str) -> set[tuple[int, str]]:
    """``(count, unit)`` for each period stated in ``text``."""
    found = set()
    for number, unit in _PERIOD.findall(text):
        value = _NUMBER_WORDS.get(number.lower()) or int(number)
        name = "_".join(unit.lower().split())
        found.add((value, "day" if name == "calendar_day" else name))
    return found


def _is_verbatim(span: EvidenceSpan, source: CanonicalSource | None) -> bool:
    if span.source is SpanSource.REGULATION:
        return True  # sliced from checksum-verified text in this same request
    if source is None or span.version_key is None:
        return False
    try:
        document = source.document(span.version_key)
    except LookupError:
        return False
    return (
        document.canonical_text[span.start : span.end] == span.text
        and document.quotable_block(span.start, span.end) is not None
    )


def validate_selection(
    question: str, selected: Sequence[EvidenceSpan], source: CanonicalSource | None
) -> tuple[tuple[EvidenceSpan, ...], tuple[tuple[str, Rejection], ...]]:
    accepted: list[EvidenceSpan] = []
    rejected: list[tuple[str, Rejection]] = []
    needs_period = _ASKS_FOR_A_PERIOD.search(question) is not None
    for span in selected:
        if not _is_verbatim(span, source):
            rejected.append((span.span_id, Rejection.NOT_VERBATIM))
        elif not addresses(question, f"{span.context}. {span.text}"):
            rejected.append((span.span_id, Rejection.DIFFERENT_OBLIGATION))
        elif needs_period and not (quantities(span.text) or _UNCOUNTED_PERIOD.search(span.text)):
            rejected.append((span.span_id, Rejection.NO_PERIOD_STATED))
        else:
            accepted.append(span)
    return tuple(accepted), tuple(rejected)


def _kind(span: EvidenceSpan) -> str:
    """A bank's own target and a stated rule are different things and never conflict."""
    return "target" if "target" in span.text.lower() else "rule"


def _disagree(first: set[tuple[int, str]], second: set[tuple[int, str]]) -> bool:
    for unit in {u for _, u in first} & {u for _, u in second}:
        if not {n for n, u in first if u == unit} & {n for n, u in second if u == unit}:
            return True
    return False


def find_conflicts(
    accepted: Sequence[EvidenceSpan], offered: Sequence[EvidenceSpan]
) -> tuple[tuple[EvidenceSpan, EvidenceSpan], ...]:
    """Pairs from different documents giving different periods for the same duty."""
    pairs: list[tuple[EvidenceSpan, EvidenceSpan]] = []
    seen: set[frozenset[str]] = set()
    for span in accepted:
        periods, about = quantities(span.text), topics(span.text)
        for other in offered:
            key = frozenset((span.span_id, other.span_id))
            if (
                other.doc_id == span.doc_id
                or key in seen
                or _kind(other) != _kind(span)
                or not about & topics(other.text)
                or not _disagree(periods, quantities(other.text))
            ):
                continue
            seen.add(key)
            pairs.append((span, other))
    return tuple(pairs)
