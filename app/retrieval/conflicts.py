"""Policy conflict resolution from structured authority, scope and explicit overrides (Task 21).

The caller supplies *claims* (a rule, a value and the exact span that states it), each with an
authority rank it has established, a scope, and optionally *explicit overrides* citing the text
that overrides another claim. Nothing here knows an authority hierarchy and nothing here compares
dates: whether a document is in force on the date is the lifecycle engine's decision, applied as
step 2. Recency is never an input, so it cannot decide anything.

Per rule (and per kind of rule), the steps are:

1. canonical evidence: the quoted span is verbatim in the stored version and may be quoted;
2. temporal eligibility: the version has an eligible decision for ``as_of`` (no decision, no claim);
3. same rule and applicable scope: claims only compete inside one ``(rule_key, kind)`` group, and a
   claim whose scope is not within the question's ``applies_to`` is set aside;
4. established authority and authorized explicit overrides: an override counts only if its
   evidence is canonical and eligible and its author's established rank is at least the rank of
   the claim it overrides; otherwise it is ignored and reported;
5. resolve only when precedence is supported, otherwise abstain (``UNRESOLVED``).

**Trusted input only.** The resolver does not read text. It needs claims, authority ranks, scopes
and overrides that a trusted, validated step has already extracted and checked against the
document; it re-checks only that each quoted span is verbatim, quotable and eligible. An
unverified model assertion that "document X overrides document Y" must never be passed in as an
``ExplicitOverride``: whether the quoted wording really overrides anything is the future
extraction step's responsibility, and until it exists no override can be treated as authorized.

An override is accepted only if all of these hold: its evidence is canonical, quotable and in an
eligible version; its claim survived steps 1-3; its author's *established* rank is at least the
rank of the claim it overrides; and its scope is no narrower than the overridden claim's. Equal
rank alone, or a newer document, never establishes precedence.

An internal bank target and a regulatory limit are different kinds of rule: a bank may set a
stricter target than the law allows, so they are never compared with each other. Each is resolved
within its own kind and both are reported.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.lifecycle.eligibility import EligibilityDecision, Reason
from app.lifecycle.facts import Checkpoint
from app.retrieval.canonical import CanonicalSource
from app.retrieval.eligible import Gate, validate_decisions
from app.schemas.answer import RefusalReason

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")
NonBlank = Annotated[str, Field(min_length=1, pattern=r"\S")]


class RuleKind(StrEnum):
    BANK_TARGET = "bank_target"  # an internal target or procedure the bank sets for itself
    REGULATORY_LIMIT = "regulatory_limit"  # a limit set by regulation
    OTHER = "other"


class ClaimGate(StrEnum):
    EVIDENCE_NOT_CANONICAL = "evidence_not_canonical"
    NOT_QUOTABLE = "not_quotable"  # recognized_only OCR
    UNKNOWN_VERSION = "unknown_version"
    SCOPE_NOT_APPLICABLE = "scope_not_applicable"


class OverrideGate(StrEnum):
    INVALID_EVIDENCE = "invalid_evidence"
    OVERRIDER_EXCLUDED = "overrider_excluded"  # its claim or its evidence version is unusable
    OVERRIDDEN_EXCLUDED = "overridden_excluded"
    NOT_AUTHORIZED = "not_authorized"  # author's established rank is below, or not established
    SCOPE_NOT_COVERED = "scope_not_covered"  # the override is narrower than the claim it overrides
    DIFFERENT_RULE = "different_rule"


class ResolutionStatus(StrEnum):
    AGREEMENT = "agreement"  # all usable claims state the same value: no conflict
    RESOLVED = "resolved"  # a conflict with supported precedence
    UNRESOLVED = "unresolved"  # a conflict without supported precedence: abstain
    NO_EVIDENCE = "no_evidence"  # no claim survived the earlier steps


class ResolutionBasis(StrEnum):
    SINGLE_VALUE = "single_value"
    EXPLICIT_OVERRIDE = "explicit_override"
    AUTHORITY = "authority"


class UnresolvedReason(StrEnum):
    AUTHORITY_TIE = "authority_tie"
    AUTHORITY_UNESTABLISHED = "authority_unestablished"
    OVERRIDE_CYCLE = "override_cycle"


class Authority(BaseModel):
    """An established authority rank (higher outranks lower) and where it comes from.
    ``rank=None`` means authority is not established; it never ranks above or below anything."""

    model_config = _FROZEN

    rank: Annotated[int, Field(ge=0)] | None
    basis: NonBlank


class ClaimEvidence(BaseModel):
    """The span of a stored version that states a claim or an override."""

    model_config = _FROZEN

    version_key: NonBlank
    start: Annotated[int, Field(ge=0)]
    end: int
    quote: NonBlank

    @model_validator(mode="after")
    def _check_span(self) -> Self:
        if self.end - self.start != len(self.quote):
            raise ValueError("end - start must equal the length of quote")
        return self


class RuleClaim(BaseModel):
    model_config = _FROZEN

    claim_id: NonBlank
    rule_key: NonBlank
    kind: RuleKind
    value: NonBlank
    scope: frozenset[str] = frozenset()
    authority: Authority
    evidence: ClaimEvidence


class ExplicitOverride(BaseModel):
    model_config = _FROZEN

    override_id: NonBlank
    overriding_claim_id: NonBlank
    overridden_claim_id: NonBlank
    evidence: ClaimEvidence


@dataclass(frozen=True, slots=True)
class ExcludedClaim:
    claim_id: str
    reason: Reason | Gate | ClaimGate


@dataclass(frozen=True, slots=True)
class IgnoredOverride:
    override_id: str
    reason: OverrideGate


@dataclass(frozen=True, slots=True)
class Resolution:
    rule_key: str
    kind: RuleKind
    status: ResolutionStatus
    value: str | None
    winning_claim_ids: tuple[str, ...]
    basis: ResolutionBasis | None
    unresolved_reason: UnresolvedReason | None
    excluded: tuple[ExcludedClaim, ...]
    ignored_overrides: tuple[IgnoredOverride, ...]

    @property
    def refusal_reason(self) -> RefusalReason | None:
        """The refusal that goes with this outcome, if the answer must abstain."""
        if self.status is ResolutionStatus.UNRESOLVED:
            return RefusalReason.UNRESOLVED_CONFLICT
        if self.status is ResolutionStatus.NO_EVIDENCE:
            return RefusalReason.MISSING_EVIDENCE
        return None


def resolve_conflicts(
    claims: Iterable[RuleClaim],
    overrides: Iterable[ExplicitOverride],
    source: CanonicalSource,
    decisions: Mapping[str, EligibilityDecision],
    as_of: date,
    *,
    checkpoint: Checkpoint,
    applies_to: frozenset[str] = frozenset(),
) -> tuple[Resolution, ...]:
    """One ``Resolution`` per ``(rule_key, kind)``, in a stable order independent of input order."""
    validate_decisions(decisions, checkpoint, as_of)
    ordered = sorted(claims, key=lambda c: c.claim_id)
    if len({c.claim_id for c in ordered}) != len(ordered):
        raise ValueError("claim ids must be unique")
    by_id = {c.claim_id: c for c in ordered}
    override_list = sorted(overrides, key=lambda o: o.override_id)
    for item in override_list:
        if item.overriding_claim_id not in by_id or item.overridden_claim_id not in by_id:
            raise ValueError(f"override {item.override_id} names a claim that was not supplied")

    groups: dict[tuple[str, RuleKind], list[RuleClaim]] = defaultdict(list)
    for claim in ordered:
        groups[(claim.rule_key, claim.kind)].append(claim)

    def usable(claim: RuleClaim) -> Reason | Gate | ClaimGate | None:
        return (
            _evidence_problem(claim.evidence, source)
            or _eligibility_problem(claim.evidence.version_key, decisions)
            or (None if claim.scope <= applies_to else ClaimGate.SCOPE_NOT_APPLICABLE)
        )

    results: list[Resolution] = []
    for (rule_key, kind), members in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1].value)):
        excluded: list[ExcludedClaim] = []
        remaining: list[RuleClaim] = []
        for claim in members:
            problem = usable(claim)
            if problem is None:
                remaining.append(claim)
            else:
                excluded.append(ExcludedClaim(claim.claim_id, problem))
        member_ids = {c.claim_id for c in members}
        accepted, ignored = _authorized_overrides(
            [o for o in override_list if o.overriding_claim_id in member_ids],
            by_id,
            {c.claim_id for c in remaining},
            member_ids,
            source,
            decisions,
        )
        results.append(_resolve_group(rule_key, kind, remaining, accepted, excluded, ignored))
    return tuple(results)


def _evidence_problem(evidence: ClaimEvidence, source: CanonicalSource) -> ClaimGate | None:
    """Step 1: the span is verbatim in the stored version and may be quoted."""
    try:
        document = source.document(evidence.version_key)
    except LookupError:
        return ClaimGate.UNKNOWN_VERSION
    if document.canonical_text[evidence.start : evidence.end] != evidence.quote:
        return ClaimGate.EVIDENCE_NOT_CANONICAL
    if document.quotable_block(evidence.start, evidence.end) is None:
        return ClaimGate.NOT_QUOTABLE
    return None


def _eligibility_problem(
    version_key: str, decisions: Mapping[str, EligibilityDecision]
) -> Reason | Gate | None:
    """Step 2: no decision means not usable; an ineligible decision gives its own reason."""
    decision = decisions.get(version_key)
    if decision is None:
        return Gate.NO_DECISION
    return None if decision.eligible else decision.reason


def _authorized_overrides(
    overrides: list[ExplicitOverride],
    by_id: Mapping[str, RuleClaim],
    remaining_ids: set[str],
    member_ids: set[str],
    source: CanonicalSource,
    decisions: Mapping[str, EligibilityDecision],
) -> tuple[list[ExplicitOverride], tuple[IgnoredOverride, ...]]:
    accepted: list[ExplicitOverride] = []
    ignored: list[IgnoredOverride] = []
    for item in overrides:
        gate = _override_problem(item, by_id, remaining_ids, member_ids, source, decisions)
        if gate is None:
            accepted.append(item)
        else:
            ignored.append(IgnoredOverride(item.override_id, gate))
    return accepted, tuple(ignored)


def _override_problem(
    item: ExplicitOverride,
    by_id: Mapping[str, RuleClaim],
    remaining_ids: set[str],
    member_ids: set[str],
    source: CanonicalSource,
    decisions: Mapping[str, EligibilityDecision],
) -> OverrideGate | None:
    if item.overridden_claim_id not in member_ids:
        return OverrideGate.DIFFERENT_RULE
    if _evidence_problem(item.evidence, source) is not None:
        return OverrideGate.INVALID_EVIDENCE
    if (
        item.overriding_claim_id not in remaining_ids
        or _eligibility_problem(item.evidence.version_key, decisions) is not None
    ):
        return OverrideGate.OVERRIDER_EXCLUDED
    if item.overridden_claim_id not in remaining_ids:
        return OverrideGate.OVERRIDDEN_EXCLUDED
    overrider, overridden = by_id[item.overriding_claim_id], by_id[item.overridden_claim_id]
    if not overrider.scope <= overridden.scope:  # it must apply wherever the overridden claim does
        return OverrideGate.SCOPE_NOT_COVERED
    over, under = overrider.authority.rank, overridden.authority.rank
    if over is None or under is None or over < under:
        return OverrideGate.NOT_AUTHORIZED
    return None


def _normalized(value: str) -> str:
    return " ".join(value.split()).casefold()


def _resolve_group(
    rule_key: str,
    kind: RuleKind,
    remaining: list[RuleClaim],
    overrides: list[ExplicitOverride],
    excluded: list[ExcludedClaim],
    ignored: tuple[IgnoredOverride, ...],
) -> Resolution:
    def done(
        status: ResolutionStatus,
        winners: list[RuleClaim],
        basis: ResolutionBasis | None = None,
        reason: UnresolvedReason | None = None,
    ) -> Resolution:
        winners = sorted(winners, key=lambda c: c.claim_id)
        return Resolution(
            rule_key=rule_key,
            kind=kind,
            status=status,
            value=winners[0].value
            if winners and status is not ResolutionStatus.UNRESOLVED
            else None,
            winning_claim_ids=tuple(c.claim_id for c in winners)
            if status in (ResolutionStatus.AGREEMENT, ResolutionStatus.RESOLVED)
            else (),
            basis=basis,
            unresolved_reason=reason,
            excluded=tuple(excluded),
            ignored_overrides=ignored,
        )

    if not remaining:
        return done(ResolutionStatus.NO_EVIDENCE, [])
    if len({_normalized(c.value) for c in remaining}) == 1:
        return done(ResolutionStatus.AGREEMENT, remaining, ResolutionBasis.SINGLE_VALUE)

    if _has_cycle(overrides):
        return done(ResolutionStatus.UNRESOLVED, [], reason=UnresolvedReason.OVERRIDE_CYCLE)
    overridden = {o.overridden_claim_id for o in overrides}
    active = {o.overridden_claim_id for o in overrides if o.overriding_claim_id not in overridden}
    survivors = [c for c in remaining if c.claim_id not in active]
    if len({_normalized(c.value) for c in survivors}) == 1 and active:
        return done(ResolutionStatus.RESOLVED, survivors, ResolutionBasis.EXPLICIT_OVERRIDE)

    ranks = [c.authority.rank for c in survivors]
    if any(rank is None for rank in ranks):
        return done(
            ResolutionStatus.UNRESOLVED, [], reason=UnresolvedReason.AUTHORITY_UNESTABLISHED
        )
    top = max(rank for rank in ranks if rank is not None)
    leaders = [c for c in survivors if c.authority.rank == top]
    if len({_normalized(c.value) for c in leaders}) != 1:
        return done(ResolutionStatus.UNRESOLVED, [], reason=UnresolvedReason.AUTHORITY_TIE)
    return done(ResolutionStatus.RESOLVED, leaders, ResolutionBasis.AUTHORITY)


def _has_cycle(overrides: list[ExplicitOverride]) -> bool:
    edges: dict[str, set[str]] = defaultdict(set)
    for item in overrides:
        edges[item.overriding_claim_id].add(item.overridden_claim_id)
    state: dict[str, int] = {}  # 1 = on the current path, 2 = finished

    def visit(node: str) -> bool:
        state[node] = 1
        for nxt in sorted(edges.get(node, ())):
            if state.get(nxt) == 1 or (nxt not in state and visit(nxt)):
                return True
        state[node] = 2
        return False

    return any(node not in state and visit(node) for node in sorted(edges))
