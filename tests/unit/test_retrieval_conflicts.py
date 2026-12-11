"""Slice 4: conflict resolution from structured authority, scope and explicit overrides.

Steps under test, in order: (1) canonical evidence, (2) temporal eligibility, (3) same rule and
applicable scope, (4) authority and authorized explicit overrides, (5) resolve only if supported.
Authority ranks are inputs supplied by the caller; nothing here knows a hierarchy. Synthetic
documents and hand-written lifecycle facts only.
"""

from datetime import date
from typing import Any

import pytest

from app.lifecycle.eligibility import EligibilityDecision, Reason, evaluate
from app.lifecycle.facts import LifecycleFact
from app.retrieval.conflicts import (
    Authority,
    ClaimGate,
    ExplicitOverride,
    IgnoredOverride,
    OverrideGate,
    ResolutionBasis,
    ResolutionStatus,
    RuleClaim,
    RuleKind,
    UnresolvedReason,
    resolve_conflicts,
)
from app.retrieval.eligible import Gate
from app.schemas.answer import RefusalReason
from tests.unit.lifecycle_builders import R1, R2, in_force, key
from tests.unit.metadata_builders import document, para
from tests.unit.test_retrieval_vector import FakeCanonical

AS_OF = date(2026, 12, 5)
TEXTS = {
    "POL-A": "Provisional credit is posted within 7 business days.",
    "POL-B": "Provisional credit is posted within 10 business days.",
    "OLD-A": "Provisional credit is posted within 3 business days.",
    "REG-E": "A financial institution must provisionally credit within 10 business days.",
    "JOB-1": "Provisional credit is posted within 5 business days.",
    "BUL-1": "This bulletin overrides the posting deadline in POL-A.",
    "BUL-2": "This bulletin overrides the posting deadline in POL-B.",
    "FUT-1": "Provisional credit will be posted within 2 business days.",
}
DOCS = {key(d, 1): document(para(t)) for d, t in TEXTS.items()}
DOCS[key("SCN-1", 1)] = document(para("Recognised scan text."), ocr=True)
SOURCE = FakeCanonical(DOCS)


def facts() -> list[LifecycleFact]:
    starts = {"FUT-1": date(2027, 6, 1)}
    return [
        f for d in [*TEXTS, "SCN-1"] for f in in_force(d, 1, starts.get(d, date(2020, 1, 1)), at=R1)
    ]


DECISIONS: dict[str, EligibilityDecision] = evaluate(facts(), R1, AS_OF)


def evidence(doc: str, quote: str | None = None) -> dict[str, Any]:
    text = DOCS[key(doc, 1)].canonical_text
    quote = quote or text
    start = text.index(quote)
    return {"version_key": key(doc, 1), "start": start, "end": start + len(quote), "quote": quote}


def claim(
    claim_id: str,
    doc: str,
    value: str,
    *,
    rank: int | None = 2,
    kind: RuleKind = RuleKind.BANK_TARGET,
    scope: frozenset[str] = frozenset(),
    rule: str = "provisional_credit.posting",
) -> RuleClaim:
    return RuleClaim(
        claim_id=claim_id,
        rule_key=rule,
        kind=kind,
        value=value,
        scope=scope,
        authority=Authority(rank=rank, basis="test input"),
        evidence=evidence(doc),
    )


def override(over: str, overridden: str, doc: str) -> ExplicitOverride:
    return ExplicitOverride(
        override_id=f"{over}>{overridden}",
        overriding_claim_id=over,
        overridden_claim_id=overridden,
        evidence=evidence(doc),
    )


def resolve(
    claims: list[RuleClaim],
    overrides: list[ExplicitOverride] | None = None,
    applies_to: frozenset[str] = frozenset(),
) -> Any:
    (only,) = resolve_conflicts(
        claims, overrides or [], SOURCE, DECISIONS, AS_OF, checkpoint=R1, applies_to=applies_to
    )
    return only


def test_claims_that_agree_are_not_a_conflict() -> None:
    result = resolve(
        [claim("a", "POL-A", "7 business days"), claim("b", "JOB-1", "7 Business  Days")]
    )
    assert result.status is ResolutionStatus.AGREEMENT
    assert result.basis is ResolutionBasis.SINGLE_VALUE
    assert set(result.winning_claim_ids) == {"a", "b"}


def test_a_higher_established_authority_wins_a_conflict() -> None:
    result = resolve(
        [claim("high", "POL-A", "7 days", rank=3), claim("low", "JOB-1", "5 days", rank=1)]
    )
    assert result.status is ResolutionStatus.RESOLVED
    assert (result.value, result.winning_claim_ids) == ("7 days", ("high",))
    assert result.basis is ResolutionBasis.AUTHORITY


def test_equal_authority_without_an_override_is_unresolved_and_refuses() -> None:
    result = resolve([claim("a", "POL-A", "7 days"), claim("b", "POL-B", "10 days")])
    assert result.status is ResolutionStatus.UNRESOLVED
    assert result.unresolved_reason is UnresolvedReason.AUTHORITY_TIE
    assert result.value is None
    assert result.refusal_reason is RefusalReason.UNRESOLVED_CONFLICT


def test_recency_never_decides_a_conflict() -> None:
    # JOB-1 and POL-B differ in nothing but identity here; neither document's date is an input.
    pair = [claim("newer", "POL-B", "10 days"), claim("older", "JOB-1", "5 days")]
    forward, backward = resolve(pair), resolve(list(reversed(pair)))
    assert forward.status is backward.status is ResolutionStatus.UNRESOLVED


def test_a_newer_claim_of_lower_authority_loses_to_an_older_higher_one() -> None:
    result = resolve(
        [claim("old", "OLD-A", "3 days", rank=5), claim("new", "POL-B", "10 days", rank=1)]
    )
    assert result.winning_claim_ids == ("old",)


def test_unestablished_authority_blocks_resolution() -> None:
    result = resolve(
        [claim("known", "POL-A", "7 days", rank=3), claim("unknown", "JOB-1", "5 days", rank=None)]
    )
    assert result.status is ResolutionStatus.UNRESOLVED
    assert result.unresolved_reason is UnresolvedReason.AUTHORITY_UNESTABLISHED


def test_an_authorized_explicit_override_resolves_a_tie() -> None:
    claims = [claim("bulletin", "BUL-1", "5 days"), claim("policy", "POL-A", "7 days")]
    result = resolve(claims, [override("bulletin", "policy", "BUL-1")])
    assert result.status is ResolutionStatus.RESOLVED
    assert result.basis is ResolutionBasis.EXPLICIT_OVERRIDE
    assert result.winning_claim_ids == ("bulletin",)


def test_an_override_by_a_lower_authority_is_ignored_and_reported() -> None:
    claims = [claim("aid", "JOB-1", "5 days", rank=1), claim("policy", "POL-A", "7 days", rank=3)]
    result = resolve(claims, [override("aid", "policy", "JOB-1")])
    assert result.winning_claim_ids == ("policy",)
    assert result.basis is ResolutionBasis.AUTHORITY
    assert result.ignored_overrides == (IgnoredOverride("aid>policy", OverrideGate.NOT_AUTHORIZED),)


def test_an_override_from_an_ineligible_version_is_ignored() -> None:
    claims = [claim("future", "FUT-1", "2 days"), claim("policy", "POL-A", "7 days")]
    result = resolve(claims, [override("future", "policy", "FUT-1")])
    assert result.value == "7 days"  # the only claim still eligible
    assert {e.claim_id: e.reason for e in result.excluded} == {"future": Reason.NOT_YET_EFFECTIVE}
    assert result.ignored_overrides[0].reason is OverrideGate.OVERRIDER_EXCLUDED


def test_an_override_whose_quote_is_not_in_the_document_is_ignored() -> None:
    forged = ExplicitOverride(
        override_id="forged",
        overriding_claim_id="bulletin",
        overridden_claim_id="policy",
        evidence={
            **evidence("BUL-1"),
            "quote": "This bulletin overrides the posting deadline in POL-B.",
        },
    )
    claims = [claim("bulletin", "BUL-1", "5 days"), claim("policy", "POL-A", "7 days")]
    result = resolve(claims, [forged])
    assert result.status is ResolutionStatus.UNRESOLVED
    assert result.ignored_overrides == (IgnoredOverride("forged", OverrideGate.INVALID_EVIDENCE),)


def test_overrides_that_cancel_each_other_are_unresolved() -> None:
    claims = [claim("a", "BUL-1", "5 days"), claim("b", "BUL-2", "10 days")]
    result = resolve(claims, [override("a", "b", "BUL-1"), override("b", "a", "BUL-2")])
    assert result.status is ResolutionStatus.UNRESOLVED
    assert result.unresolved_reason is UnresolvedReason.OVERRIDE_CYCLE


def test_a_bank_target_and_a_regulatory_limit_do_not_conflict() -> None:
    claims = [
        claim("target", "POL-A", "7 business days", kind=RuleKind.BANK_TARGET),
        claim("limit", "REG-E", "10 business days", kind=RuleKind.REGULATORY_LIMIT, rank=9),
    ]
    results = resolve_conflicts(claims, [], SOURCE, DECISIONS, AS_OF, checkpoint=R1)
    assert {(r.kind, r.status, r.value) for r in results} == {
        (RuleKind.BANK_TARGET, ResolutionStatus.AGREEMENT, "7 business days"),
        (RuleKind.REGULATORY_LIMIT, ResolutionStatus.AGREEMENT, "10 business days"),
    }


def test_two_bank_targets_still_conflict_next_to_a_regulatory_limit() -> None:
    claims = [
        claim("a", "POL-A", "7 days"),
        claim("b", "POL-B", "10 days"),
        claim("limit", "REG-E", "10 days", kind=RuleKind.REGULATORY_LIMIT, rank=9),
    ]
    by_kind = {
        r.kind: r for r in resolve_conflicts(claims, [], SOURCE, DECISIONS, AS_OF, checkpoint=R1)
    }
    assert by_kind[RuleKind.BANK_TARGET].status is ResolutionStatus.UNRESOLVED
    assert by_kind[RuleKind.REGULATORY_LIMIT].status is ResolutionStatus.AGREEMENT


def test_eligibility_is_checked_before_authority() -> None:
    claims = [
        claim("future", "FUT-1", "2 days", rank=9),
        claim("policy", "POL-A", "7 days", rank=1),
    ]
    result = resolve(claims)
    assert result.winning_claim_ids == ("policy",)
    assert result.excluded[0].reason is Reason.NOT_YET_EFFECTIVE


def raw_claim(
    claim_id: str, value: str, evidence_fields: dict[str, Any], rank: int = 9
) -> RuleClaim:
    return RuleClaim(
        claim_id=claim_id,
        rule_key="provisional_credit.posting",
        kind=RuleKind.BANK_TARGET,
        value=value,
        authority=Authority(rank=rank, basis="test"),
        evidence=evidence_fields,
    )


def test_a_version_without_a_decision_is_excluded() -> None:
    stranger = raw_claim("x", "1 day", evidence("POL-A") | {"version_key": key("NEW-9", 1)})
    source = FakeCanonical({**DOCS, key("NEW-9", 1): DOCS[key("POL-A", 1)]})
    (result,) = resolve_conflicts([stranger], [], source, DECISIONS, AS_OF, checkpoint=R1)
    assert result.status is ResolutionStatus.NO_EVIDENCE
    assert result.excluded[0].reason is Gate.NO_DECISION


def test_evidence_is_validated_against_canonical_text_first() -> None:
    forged = raw_claim(
        "forged",
        "1 day",
        evidence("POL-A") | {"quote": "Provisional credit is posted within 9 business days."},
    )
    scan = raw_claim("scan", "4 days", evidence("SCN-1"))
    (result,) = resolve_conflicts([forged, scan], [], SOURCE, DECISIONS, AS_OF, checkpoint=R1)
    assert result.status is ResolutionStatus.NO_EVIDENCE
    assert {e.claim_id: e.reason for e in result.excluded} == {
        "forged": ClaimGate.EVIDENCE_NOT_CANONICAL,
        "scan": ClaimGate.NOT_QUOTABLE,
    }
    assert result.refusal_reason is RefusalReason.MISSING_EVIDENCE


def test_claims_outside_the_applicable_scope_are_set_aside() -> None:
    claims = [
        claim("card", "POL-A", "7 days", scope=frozenset({"card"})),
        claim("deposit", "POL-B", "10 days", scope=frozenset({"deposit"})),
    ]
    result = resolve(claims, applies_to=frozenset({"card"}))
    assert result.winning_claim_ids == ("card",)
    assert result.excluded[0].reason is ClaimGate.SCOPE_NOT_APPLICABLE


def test_a_more_specific_scope_does_not_win_by_itself() -> None:
    claims = [
        claim("general", "POL-A", "7 days"),
        claim("specific", "POL-B", "10 days", scope=frozenset({"card"})),
    ]
    result = resolve(claims, applies_to=frozenset({"card"}))
    assert result.status is ResolutionStatus.UNRESOLVED


def test_different_rules_are_resolved_separately() -> None:
    claims = [
        claim("a", "POL-A", "7 days", rule="posting"),
        claim("b", "POL-B", "10 days", rule="notice"),
    ]
    results = resolve_conflicts(claims, [], SOURCE, DECISIONS, AS_OF, checkpoint=R1)
    assert {r.rule_key: r.status for r in results} == {
        "posting": ResolutionStatus.AGREEMENT,
        "notice": ResolutionStatus.AGREEMENT,
    }


def test_no_claims_means_no_evidence_not_a_conflict() -> None:
    assert resolve_conflicts([], [], SOURCE, DECISIONS, AS_OF, checkpoint=R1) == ()


def test_the_result_does_not_depend_on_input_order() -> None:
    claims = [
        claim("a", "POL-A", "7 days"),
        claim("b", "POL-B", "10 days"),
        claim("c", "JOB-1", "5 days", rank=1),
    ]
    assert resolve(claims) == resolve(list(reversed(claims)))


def test_decisions_for_another_date_are_refused() -> None:
    with pytest.raises(ValueError, match="as_of"):
        resolve_conflicts(
            [claim("a", "POL-A", "7 days")], [], SOURCE, DECISIONS, date(2026, 12, 6), checkpoint=R1
        )


def test_a_claim_needs_a_rule_a_value_and_a_real_span() -> None:
    with pytest.raises(ValueError):
        claim("a", "POL-A", "  ")
    with pytest.raises(ValueError):
        raw_claim("a", "v", {**evidence("POL-A"), "end": 0})


def test_decisions_made_for_another_checkpoint_are_refused() -> None:
    other = evaluate(facts(), R2, AS_OF)
    with pytest.raises(ValueError, match="checkpoint"):
        resolve_conflicts([claim("a", "POL-A", "7 days")], [], SOURCE, other, AS_OF, checkpoint=R1)


def test_an_override_narrower_than_the_claim_it_overrides_is_ignored() -> None:
    claims = [
        claim("narrow", "BUL-1", "5 days", scope=frozenset({"card"})),
        claim("general", "POL-A", "7 days"),
    ]
    result = resolve(
        claims, [override("narrow", "general", "BUL-1")], applies_to=frozenset({"card"})
    )
    assert result.status is ResolutionStatus.UNRESOLVED  # equal rank alone decides nothing
    assert result.ignored_overrides == (
        IgnoredOverride("narrow>general", OverrideGate.SCOPE_NOT_COVERED),
    )


def test_an_override_at_least_as_broad_as_the_overridden_claim_is_accepted() -> None:
    claims = [
        claim("general", "BUL-1", "5 days"),
        claim("narrow", "POL-A", "7 days", scope=frozenset({"card"})),
    ]
    result = resolve(
        claims, [override("general", "narrow", "BUL-1")], applies_to=frozenset({"card"})
    )
    assert result.status is ResolutionStatus.RESOLVED
    assert result.basis is ResolutionBasis.EXPLICIT_OVERRIDE
    assert result.winning_claim_ids == ("general",)


def test_an_override_between_claims_without_established_authority_is_not_authorized() -> None:
    claims = [claim("a", "BUL-1", "5 days", rank=None), claim("b", "POL-A", "7 days", rank=None)]
    result = resolve(claims, [override("a", "b", "BUL-1")])
    assert result.status is ResolutionStatus.UNRESOLVED
    assert result.ignored_overrides == (IgnoredOverride("a>b", OverrideGate.NOT_AUTHORIZED),)


def test_equal_rank_without_an_override_never_decides_and_newer_never_matters() -> None:
    claims = [claim("a", "POL-A", "7 days"), claim("b", "POL-B", "10 days")]
    result = resolve(claims)
    assert result.unresolved_reason is UnresolvedReason.AUTHORITY_TIE
