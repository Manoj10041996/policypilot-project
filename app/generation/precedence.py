"""What to do when accepted passages state different periods for the same duty.

Three things may settle it, in this order, and nothing else does:

1. **Applicability.** A rule stated for another product than the one asked about is set aside.
2. **Scope.** Rules for different products, or a condition's exception beside a general rule,
   do not contradict each other; they are all shown.
3. **Recorded supersession.** ``app.retrieval.conflicts`` picks a winner only when the catalog's
   lineage says one of the two versions supersedes the other.

No document type outranks another and a newer document wins nothing by being newer: the project
has no approved ranking. Wording inside a document that claims to override another is not yet
read as an override. Otherwise the disagreement stands and the answer abstains.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final

from app.generation.relevance import topics
from app.generation.spans import EvidenceSpan
from app.generation.validation import quantities
from app.lifecycle.eligibility import EligibilityDecision
from app.lifecycle.facts import Checkpoint
from app.retrieval.canonical import CanonicalSource
from app.retrieval.conflicts import (
    Authority,
    ClaimEvidence,
    ResolutionStatus,
    RuleClaim,
    RuleKind,
    resolve_conflicts,
)

_PRODUCTS: Final = {
    "debit card": r"\bdebit\b",
    "ATM": r"\bATM\b",
    "credit card": r"\bcredit[- ]card",
    "prepaid": r"\bprepaid\b",
    "QuickSend": r"\bquicksend\b|\bP2P\b|\bperson[- ]to[- ]person\b",
    "ACH": r"\bACH\b",
    "wire": r"\bwires?\b",
}
_CONDITIONS: Final = {
    "new account": r"\bnew[- ]accounts?\b",
    "point of sale": r"\bpoint[- ]of[- ]sale\b|\bPOS\b",
    "foreign": r"\bforeign\b|\binternational\b",
}

Pair = tuple[EvidenceSpan, EvidenceSpan]


@dataclass(frozen=True)
class Adjudication:
    unresolved: tuple[Pair, ...]
    quoted: tuple[EvidenceSpan, ...]  # what to show when nothing is unresolved
    notes: tuple[str, ...]  # why something was set aside, preferred or shown together


def _named(patterns: Mapping[str, str], text: str) -> frozenset[str]:
    return frozenset(
        name for name, pattern in patterns.items() if re.search(pattern, text, re.IGNORECASE)
    )


def _words(span: EvidenceSpan) -> str:
    return f"{span.context} {span.text}"


def _label(span: EvidenceSpan) -> str:
    return f"{span.doc_id} v{span.version}"


def adjudicate(
    question: str,
    accepted: Sequence[EvidenceSpan],
    conflicts: Sequence[Pair],
    *,
    source: CanonicalSource,
    decisions: Mapping[str, EligibilityDecision],
    as_of: date,
    checkpoint: Checkpoint,
    supersedes: frozenset[tuple[str, str]],
) -> Adjudication:
    asked = _named(_PRODUCTS, question)

    def applies(span: EvidenceSpan) -> bool:
        products = _named(_PRODUCTS, _words(span))
        return not asked or not products or bool(asked & products)

    quoted: dict[str, EvidenceSpan] = {s.span_id: s for s in accepted}
    unresolved: list[Pair] = []
    notes: list[str] = []
    dropped: set[str] = set()

    for first, second in conflicts:
        outside = [s for s in (first, second) if not applies(s)]
        if outside:
            for span in outside:
                dropped.add(span.span_id)
                notes.append(
                    f"{_label(span)} states a period for another product, so it does not apply."
                )
            for span in (first, second):
                if applies(span):
                    quoted[span.span_id] = span
            continue

        products = [_named(_PRODUCTS, _words(s)) for s in (first, second)]
        conditions = [_named(_CONDITIONS, _words(s)) for s in (first, second)]
        different_products = all(products) and not products[0] & products[1]
        if different_products or conditions[0] != conditions[1]:
            quoted[first.span_id], quoted[second.span_id] = first, second
            notes.append(
                f"{_label(first)} and {_label(second)} state periods for different products or "
                "conditions, so both are shown."
            )
            continue

        winner = _by_supersession(
            (first, second),
            source=source,
            decisions=decisions,
            as_of=as_of,
            checkpoint=checkpoint,
            supersedes=supersedes,
        )
        if winner is None:
            unresolved.append((first, second))
            continue
        loser = second if winner is first else first
        quoted[winner.span_id] = winner
        dropped.add(loser.span_id)
        notes.append(
            f"{_label(winner)} supersedes {_label(loser)} in the recorded lineage, so its "
            "period applies."
        )

    return Adjudication(
        unresolved=tuple(unresolved),
        quoted=tuple(s for key, s in quoted.items() if key not in dropped),
        notes=tuple(dict.fromkeys(notes)),
    )


def _by_supersession(
    pair: Pair,
    *,
    source: CanonicalSource,
    decisions: Mapping[str, EligibilityDecision],
    as_of: date,
    checkpoint: Checkpoint,
    supersedes: frozenset[tuple[str, str]],
) -> EvidenceSpan | None:
    """The winner the resolver supports, with a rank that exists only for this pair and only
    because one version is recorded as superseding the other."""
    rule = "+".join(sorted(topics(pair[0].text) & topics(pair[1].text))) or "period"
    claims = []
    for span, other in (pair, pair[::-1]):
        if span.version_key is None or other.version_key is None:
            return None
        over = (span.version_key, other.version_key) in supersedes
        under = (other.version_key, span.version_key) in supersedes
        if over == under:  # no link, or a circular one
            authority = Authority(rank=None, basis="no precedence is established")
        else:
            authority = Authority(rank=1 if over else 0, basis="recorded supersession lineage")
        claims.append(
            RuleClaim(
                claim_id=span.span_id,
                rule_key=rule,
                kind=RuleKind.OTHER,
                value=", ".join(f"{n} {unit}" for n, unit in sorted(quantities(span.text))),
                authority=authority,
                evidence=ClaimEvidence(
                    version_key=span.version_key,
                    start=span.start,
                    end=span.end,
                    quote=span.text,
                ),
            )
        )
    (resolution,) = resolve_conflicts(claims, (), source, decisions, as_of, checkpoint=checkpoint)
    if resolution.status is not ResolutionStatus.RESOLVED:
        return None
    return next(s for s in pair if s.span_id == resolution.winning_claim_ids[0])
