"""Typed results of the deadline tools.

Legal limits and internal bank targets are different types and live in different fields, so a
bank target can never be read as a legal limit. A date counted in business days is a
bank-calendar result (``basis``): unless the operating calendar is verified, ``met`` stays
undetermined and only ``met_by_bank_calendar`` is filled in. Every date is computed by code from
stored case facts and the verified rule constants; the language model only reads the result.
"""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from app.core.dates import AsOfSource
from app.lifecycle.eligibility import EligibilityDecision
from app.tools.deadline_rules import RuleProvenance


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Coverage(StrEnum):
    ASSESSED = "assessed"
    NOT_COVERED = "not_covered"  # the case record says the regulation does not apply
    LIMITED_NOT_ASSESSED = "limited_not_assessed"  # limited coverage: not modelled
    UNKNOWN = "unknown"  # no or unrecognised regulation on the case record


class ObligationId(StrEnum):
    NOTICE_TIMELINESS = "notice_timeliness"  # Reg E 1005.11(b)(1) / Reg Z 1026.13(b)(1)
    WRITTEN_CONFIRMATION = "written_confirmation"  # Reg E 1005.11(b)(2)
    INITIAL_DETERMINATION = "initial_determination"  # Reg E 1005.11(c)(1)
    PROVISIONAL_CREDIT = "provisional_credit"  # Reg E 1005.11(c)(2)(i)
    PROVISIONAL_CREDIT_NOTICE = "provisional_credit_notice"  # Reg E 1005.11(c)(2)(ii)
    EXTENDED_INVESTIGATION = "extended_investigation"  # Reg E 1005.11(c)(2), (c)(3)
    RESULT_REPORT = "result_report"  # Reg E 1005.11(c)(1), (c)(2)(iv)
    ERROR_CORRECTION = "error_correction"  # Reg E 1005.11(c)(1), (c)(2)(iii)
    ACKNOWLEDGEMENT = "acknowledgement"  # Reg Z 1026.13(c)(1)
    BILLING_RESOLUTION = "billing_resolution"  # Reg Z 1026.13(c)(2)


class ObligationStatus(StrEnum):
    COMPUTED = "computed"
    NOT_APPLICABLE = "not_applicable"  # a condition or exception removes the obligation
    NOT_YET_TRIGGERED = "not_yet_triggered"  # the triggering event has not happened
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # a required fact or rule is missing


class DueDateBasis(StrEnum):
    CALENDAR_DAYS = "calendar_days"
    STATEMENT_CYCLES = "statement_cycles"
    BANK_CALENDAR = "bank_calendar"  # business days counted on the CPS-SOP-231 calendar


class Obligation(_Frozen):
    obligation: ObligationId
    reg_ref: str  # for example "12 CFR 1005.11(c)(1)"
    status: ObligationStatus
    due_date: date | None
    condition: str | None = None  # when the obligation arises, if conditional
    actual_date: date | None = None  # the recorded date the step was done, if any
    basis: DueDateBasis | None = None  # how due_date was counted
    # Compliance: actual_date <= due_date, only when both are known and the basis can decide it.
    met: bool | None = None
    met_by_bank_calendar: bool | None = None  # the same comparison for a bank-calendar date
    reasons: tuple[str, ...] = ()  # why this basis, exception or status applies
    missing_facts: tuple[str, ...] = ()
    outer_limit_date: date | None = None  # a known latest date when the exact one is not


class DerivedFacts(_Frozen):
    """Conditions recomputed from the underlying case facts (``None``: not determinable)."""

    new_account: bool | None
    point_of_sale: bool | None
    foreign_initiated: bool | None
    timely_notice: bool | None


class FactConflict(_Frozen):
    """A stored case value that disagrees with what the underlying facts show."""

    field: str
    recorded: bool | int | None
    derived: bool | int | None


class TargetStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class InternalTarget:
    """A bank target supplied by the caller, with the evidence that established it.

    ``eligibility`` must be the lifecycle decision for ``(doc_id, version)`` on the policy date:
    only an eligible, correctly identified decision is accepted. The quote is carried for the
    citation step; verifying it verbatim is not this module's job.
    """

    label: str
    business_days: int
    doc_id: str
    version: int
    quote: str
    eligibility: EligibilityDecision

    def __post_init__(self) -> None:
        if not self.label.strip() or not self.quote.strip():
            raise ValueError("an internal target needs a label and a source quote")
        if not 1 <= self.business_days <= 60:
            raise ValueError("business_days must be between 1 and 60")


class InternalTargetResult(_Frozen):
    label: str
    status: TargetStatus
    due_date: date | None
    doc_id: str
    version: int
    reason: str  # "established" or why it was rejected
    basis: DueDateBasis = DueDateBasis.BANK_CALENDAR  # bank targets count bank business days


class CaseDeadlineAssessment(_Frozen):
    case_id: str
    coverage: Coverage
    policy_as_of: date | None  # which rule versions apply; separate from the notice date
    policy_as_of_source: AsOfSource | None
    notice_date: date | None  # the trigger date from the case record
    business_day_basis: str
    rule_provenance: RuleProvenance | None
    derived: DerivedFacts | None
    conflicts: tuple[FactConflict, ...]
    obligations: tuple[Obligation, ...]  # legal limits only
    internal_targets: tuple[InternalTargetResult, ...]  # bank targets, never legal limits
    notes: tuple[str, ...]

    def obligation(self, which: ObligationId) -> Obligation:
        for item in self.obligations:
            if item.obligation is which:
                return item
        raise KeyError(which.value)
