"""Relevance labels derived locally from gold citations. Never sent to any provider.

Rules (fixed before any scoring):

* A quote is searched **only in the text of its exact cited (doc_id, version)**. A match in another
  version or document never counts; ``doc_id`` alone is never matched.
* Three ordered matching tiers; the first tier with any occurrence decides, and results are
  reported per tier: (1) exact; (2) whitespace-normalised (runs of whitespace compare equal);
  (3) controlled markup-insensitive (``markup.py``: formatting syntax such as Markdown emphasis,
  table pipes, list markers and stray spaces before punctuation is ignored; digits, signs and
  identifiers never are). Offsets are always mapped back to the original text. No fuzzy or
  semantic matching. An empty quote is reported, not matched.
* Every occurrence of the quote is used (occurrences never overlap each other, so a repetitive text
  cannot inflate the count); more than one occurrence marks the citation ambiguous.
* A chunk of that version is **relevant** when it overlaps an occurrence by at least 30% of
  ``min(quote length, chunk length)`` characters (integer test ``10 * overlap >= 3 * minimum``).
  So a quote spanning several chunks labels each chunk that holds a substantial part of it.
* **Strict** labels (a sensitivity check) need the whole quote inside one chunk.
* A question is evaluable only if some citation produced a label. A missing label is never a
  retrieval success; the question is excluded and counted with its reason.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from app.evaluation.dataset import GoldCitation, GoldRecord
from app.evaluation.embedding.markup import markup_occurrences, normalise_markup
from app.evaluation.embedding.pool import Pool

LABEL_VERSION: Final = "labels/v2"
OVERLAP_PERCENT: Final = 30
_WHITESPACE = re.compile(r"\s+")


class CitationStatus(StrEnum):
    MATCHED = "matched"
    MATCHED_NORMALISED = "matched_whitespace_normalised"
    MATCHED_MARKUP = "matched_markup_insensitive"
    VERSION_ABSENT = "version_absent"
    UNMATCHED = "unmatched"
    EMPTY_QUOTE = "empty_quote"


class Exclusion(StrEnum):
    UNANSWERABLE = "unanswerable"
    VERSION_ABSENT = "version_absent"
    UNMATCHED_QUOTES = "unmatched_quotes"


@dataclass(frozen=True)
class CitationLabel:
    citation: GoldCitation
    status: CitationStatus
    occurrences: int
    ambiguous: bool
    relevant: frozenset[str]
    strict_relevant: frozenset[str]


@dataclass(frozen=True)
class QuestionLabels:
    question_id: str
    citations: tuple[CitationLabel, ...]

    @property
    def relevant(self) -> frozenset[str]:
        return frozenset().union(*(c.relevant for c in self.citations))

    @property
    def strict_relevant(self) -> frozenset[str]:
        return frozenset().union(*(c.strict_relevant for c in self.citations))

    @property
    def evaluable(self) -> bool:
        return bool(self.relevant)

    @property
    def partial(self) -> bool:
        labelled = [bool(c.relevant) for c in self.citations]
        return any(labelled) and not all(labelled)

    @property
    def fully_matched(self) -> bool:
        """Evaluable and every citation produced a label (no partial or unmatched citation)."""
        return self.evaluable and not self.partial

    def restricted(self, allowed: frozenset[CitationStatus]) -> "QuestionLabels":
        """The same question using only citations matched at the allowed tiers."""
        return QuestionLabels(
            self.question_id, tuple(c for c in self.citations if c.status in allowed)
        )

    @property
    def exclusion(self) -> Exclusion | None:
        if self.evaluable:
            return None
        if not self.citations:
            return Exclusion.UNANSWERABLE
        if all(c.status is CitationStatus.VERSION_ABSENT for c in self.citations):
            return Exclusion.VERSION_ABSENT
        return Exclusion.UNMATCHED_QUOTES


@dataclass(frozen=True)
class LabelReport:
    questions_total: int
    evaluable: int
    partial: int
    ambiguous_citations: int
    strict_evaluable: int
    exclusions: dict[str, int]
    citation_statuses: dict[str, int]
    evaluable_ids: tuple[str, ...]
    coverage_by_tier: dict[str, int]  # evaluable questions if only the first n tiers were allowed
    ambiguous_by_tier: dict[str, int]

    def counts(self) -> dict[str, object]:
        return {
            "questions_total": self.questions_total,
            "evaluable": self.evaluable,
            "partial": self.partial,
            "ambiguous_citations": self.ambiguous_citations,
            "strict_evaluable": self.strict_evaluable,
            "exclusions": dict(sorted(self.exclusions.items())),
            "citation_statuses": dict(sorted(self.citation_statuses.items())),
            "evaluable_if_exact_only": self.coverage_by_tier["exact"],
            "evaluable_if_exact_plus_whitespace": self.coverage_by_tier["exact_plus_whitespace"],
            "evaluable_all_tiers": self.coverage_by_tier["all_tiers"],
            "ambiguous_citations_by_tier": dict(sorted(self.ambiguous_by_tier.items())),
        }


@dataclass(frozen=True)
class LabelSet:
    labels: dict[str, QuestionLabels]
    report: LabelReport


TIER_STATUSES: Final = {
    "exact": frozenset({CitationStatus.MATCHED}),
    "exact_plus_whitespace": frozenset({CitationStatus.MATCHED, CitationStatus.MATCHED_NORMALISED}),
    "all_tiers": frozenset(
        {
            CitationStatus.MATCHED,
            CitationStatus.MATCHED_NORMALISED,
            CitationStatus.MATCHED_MARKUP,
        }
    ),
}


def build_labels(gold: Iterable[GoldRecord], pool: Pool) -> LabelSet:
    labels: dict[str, QuestionLabels] = {}
    normalised: dict[tuple[str, int], tuple[str, list[int]]] = {}
    for record in gold:
        labels[record.id] = QuestionLabels(
            record.id, tuple(_label_citation(c, pool, normalised) for c in record.citations)
        )
    statuses = Counter(c.status.value for q in labels.values() for c in q.citations)
    exclusions = Counter(q.exclusion.value for q in labels.values() if q.exclusion)
    report = LabelReport(
        questions_total=len(labels),
        evaluable=sum(q.evaluable for q in labels.values()),
        partial=sum(q.partial for q in labels.values()),
        ambiguous_citations=sum(c.ambiguous for q in labels.values() for c in q.citations),
        strict_evaluable=sum(bool(q.strict_relevant) for q in labels.values()),
        exclusions=dict(exclusions),
        citation_statuses=dict(statuses),
        evaluable_ids=tuple(i for i, q in labels.items() if q.evaluable),
        coverage_by_tier={
            tier: sum(
                any(c.relevant and c.status in allowed for c in q.citations)
                for q in labels.values()
            )
            for tier, allowed in TIER_STATUSES.items()
        },
        ambiguous_by_tier=dict(
            Counter(c.status.value for q in labels.values() for c in q.citations if c.ambiguous)
        ),
    )
    return LabelSet(labels, report)


def _label_citation(
    citation: GoldCitation,
    pool: Pool,
    normalised: dict[tuple[str, int], tuple[str, list[int]]],
) -> CitationLabel:
    def result(status: CitationStatus, spans: list[tuple[int, int]] | None = None) -> CitationLabel:
        relevant: set[str] = set()
        strict: set[str] = set()
        for start, end in spans or []:
            for chunk in pool.chunks_for(citation.doc_id, citation.version):
                overlap = min(end, chunk.end) - max(start, chunk.start)
                if overlap > 0 and _enough(overlap, end - start, len(chunk.text)):
                    relevant.add(chunk.chunk_id)
                if chunk.start <= start and end <= chunk.end:
                    strict.add(chunk.chunk_id)
        count = len(spans or [])
        return CitationLabel(
            citation, status, count, count > 1, frozenset(relevant), frozenset(strict)
        )

    text = pool.texts.get((citation.doc_id, citation.version))
    if text is None:
        return result(CitationStatus.VERSION_ABSENT)
    if not citation.quote.strip():
        return result(CitationStatus.EMPTY_QUOTE)
    spans = _occurrences(text, citation.quote)
    if spans:
        return result(CitationStatus.MATCHED, spans)
    spans = _normalised_occurrences(text, citation.quote)
    if spans:
        return result(CitationStatus.MATCHED_NORMALISED, spans)
    key = (citation.doc_id, citation.version)
    if key not in normalised:  # only the exact cited version's text is ever normalised
        normalised[key] = normalise_markup(text)
    spans = markup_occurrences(*normalised[key], citation.quote)
    if spans:
        return result(CitationStatus.MATCHED_MARKUP, spans)
    return result(CitationStatus.UNMATCHED)


def _enough(overlap: int, quote_length: int, chunk_length: int) -> bool:
    return 100 * overlap >= OVERLAP_PERCENT * min(quote_length, chunk_length)


def _occurrences(text: str, quote: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = text.find(quote)
    while start != -1:
        spans.append((start, start + len(quote)))
        start = text.find(quote, start + len(quote))  # occurrences never overlap
    return spans


def _normalised_occurrences(text: str, quote: str) -> list[tuple[int, int]]:
    normalised, offsets = _normalise(text)
    needle = _WHITESPACE.sub(" ", quote.strip())
    spans: list[tuple[int, int]] = []
    start = normalised.find(needle)
    while start != -1:
        stop = start + len(needle)
        spans.append((offsets[start], offsets[stop - 1] + 1))
        start = normalised.find(needle, stop)
    return spans


def _normalise(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space; ``offsets[i]`` is the original index of char i."""
    out: list[str] = []
    offsets: list[int] = []
    previous_space = False
    for index, char in enumerate(text):
        if char.isspace():
            if previous_space:
                continue
            out.append(" ")
            previous_space = True
        else:
            out.append(char)
            previous_space = False
        offsets.append(index)
    return "".join(out), offsets
