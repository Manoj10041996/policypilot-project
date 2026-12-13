"""What to do when accepted passages state different periods for the same duty.

The approved architecture diagram's conflict order, as far as this can establish it:

1. **Applicability and scope.** A rule stated for another product than the one asked about is set
   aside; rules for different products, or a condition's exception beside a general rule, do not
   contradict each other and are all shown.
2. **Recorded supersession**, when the lineage says one version supersedes the other.
3. **Authority:** policy > standard > procedure > job aid > wiki/FAQ/email. A document's tier is
   a provisional classification from its ID prefix; an unclassified or equal tier settles nothing.

The diagram's last step, recency, is deliberately not applied (CLAUDE.md section 5: never by
recency alone), and wording that claims to override another document is not yet read. Whatever
is left stays a disagreement and the answer abstains. ``app.retrieval.conflicts`` decides the
winner from the established ranks.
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

# Higher outranks lower; "unclassified" and unknown tiers have no rank.
_TIER_RANK: Final = {
    "policy": 5,
    "standard": 4,
    "procedure": 3,
    "job_aid": 2,
    "wiki_faq_email": 1,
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
    authority: Mapping[str, str],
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

        ranks, why = _ranks((first, second), supersedes, authority)
        winner = _resolve(
            (first, second),
            ranks,
            source=source,
            decisions=decisions,
            as_of=as_of,
            checkpoint=checkpoint,
        )
        if winner is None:
            unresolved.append((first, second))
            continue
        loser = second if winner is first else first
        quoted[winner.span_id] = winner
        dropped.add(loser.span_id)
        notes.append(why.format(winner=_label(winner), loser=_label(loser)))

    return Adjudication(
        unresolved=tuple(unresolved),
        quoted=tuple(s for key, s in quoted.items() if key not in dropped),
        notes=tuple(dict.fromkeys(notes)),
    )


def _ranks(
    pair: Pair, supersedes: frozenset[tuple[str, str]], authority: Mapping[str, str]
) -> tuple[dict[str, tuple[int, str]], str]:
    """Each passage's rank and its basis, for this pair only, and how to explain a winner."""
    first, second = (s.version_key or "" for s in pair)
    over, under = (first, second) in supersedes, (second, first) in supersedes
    if over != under:  # a link one way; a circular one settles nothing
        ranks = {
            pair[0].span_id: (int(over), "recorded supersession lineage"),
            pair[1].span_id: (int(under), "recorded supersession lineage"),
        }
        return ranks, (
            "{winner} supersedes {loser} in the recorded lineage, so its period applies."
        )
    if over:
        return {}, ""
    tiers = [authority.get(key, "") for key in (first, second)]
    if all(tier in _TIER_RANK for tier in tiers):
        ranks = {
            span.span_id: (_TIER_RANK[tier], f"authority tier {tier}")
            for span, tier in zip(pair, tiers, strict=True)
        }
        high, low = sorted(tiers, key=_TIER_RANK.__getitem__, reverse=True)
        names = [
            tier.replace("_", " ").replace("faq email", "FAQ or email") for tier in (high, low)
        ]
        return ranks, (
            f"{{winner}} outranks {{loser}} ({names[0]} over {names[1]}; each document's type is "
            "classified by its document ID), so its period applies."
        )
    return {}, ""


def _resolve(
    pair: Pair,
    ranks: Mapping[str, tuple[int, str]],
    *,
    source: CanonicalSource,
    decisions: Mapping[str, EligibilityDecision],
    as_of: date,
    checkpoint: Checkpoint,
) -> EvidenceSpan | None:
    """The winner ``app.retrieval.conflicts`` supports from the established ranks, if any."""
    if not ranks or any(span.version_key is None for span in pair):
        return None
    rule = "+".join(sorted(topics(pair[0].text) & topics(pair[1].text))) or "period"
    claims = [
        RuleClaim(
            claim_id=span.span_id,
            rule_key=rule,
            kind=RuleKind.OTHER,
            value=", ".join(f"{n} {unit}" for n, unit in sorted(quantities(span.text))),
            authority=Authority(rank=ranks[span.span_id][0], basis=ranks[span.span_id][1]),
            evidence=ClaimEvidence(
                version_key=span.version_key or "",
                start=span.start,
                end=span.end,
                quote=span.text,
            ),
        )
        for span in pair
    ]
    (resolution,) = resolve_conflicts(claims, (), source, decisions, as_of, checkpoint=checkpoint)
    if resolution.status is not ResolutionStatus.RESOLVED:
        return None
    return next(s for s in pair if s.span_id == resolution.winning_claim_ids[0])
