"""Dispute deadlines from stored case facts and verified rule constants (Phase 5, slice 2).

Code computes every date; the language model only reads the result. Conventions:

- The trigger is the case's recorded ``notice_date``. ``policy_as_of`` (explicit, else the
  notice date) only selects which regulation version supplies the constants.
- The trigger date is never counted. Calendar-day periods are never rolled off a weekend or
  holiday.
- Business days are counted on the CPS-SOP-231 bank calendar. Unless that calendar is verified
  as the institution's operating calendar (12 CFR 1005.2(d)), those dates are bank-calendar
  results: compliance with them stays undetermined, and such a count never removes an
  obligation.
- A transfer after its own notice is impossible and gives insufficient evidence, as does a
  statement sent before the transfer it is supposed to show (for notice timeliness).
- Conditions are recomputed from the underlying facts (first deposit and transaction dates,
  channel, country). Stored flags and period lengths are only compared, and disagreements are
  reported. Data conventions: channel ``POS`` is a point-of-sale debit card transaction, and a
  transaction country other than ``US`` was not initiated within a state.
- A missing fact, an unverified rule or an uncovered calendar date yields "insufficient
  evidence", never a default.

Prepaid accounts: 12 CFR 1005.18(e) changes the notice window only when the institution uses
the periodic-statement alternative. The standard window is applied when the account has statement
records; without them timeliness is not assessed.

Regulation E exception (c)(2)(i)(B) concerns Regulation T securities-credit accounts. The
supplied data has only deposit, prepaid and credit accounts, so for deposit and prepaid
accounts it does not apply; any other account type is reported as not assessed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from app.core.dates import ResolvedAsOf, resolve_as_of
from app.storage.catalog_models import version_key
from app.tools.business_days import (
    BUSINESS_DAY_BASIS,
    VERIFIED_BUSINESS_DAY_BASIS,
    CalendarCoverageError,
    FederalReserveCalendar,
)
from app.tools.case_db import CaseDatabase
from app.tools.case_models import CaseEvent, CaseFacts, NoticeKind
from app.tools.deadline_models import (
    CaseDeadlineAssessment,
    Coverage,
    DerivedFacts,
    DueDateBasis,
    FactConflict,
    InternalTarget,
    InternalTargetResult,
    Obligation,
    ObligationId,
    ObligationStatus,
    TargetStatus,
)
from app.tools.deadline_rules import (
    RegEPeriods,
    RegZPeriods,
    RuleProvenance,
    RuleProvider,
    RuleUnavailable,
)

# A longer interval between two statement closing dates suggests a missing statement.
MAX_CYCLE_DAYS: Final = 32
_NON_SECURITIES_ACCOUNTS: Final = frozenset({"deposit", "prepaid"})

_REG_E_REFS: Final = {
    ObligationId.NOTICE_TIMELINESS: "12 CFR 1005.11(b)(1)(i)",
    ObligationId.WRITTEN_CONFIRMATION: "12 CFR 1005.11(b)(2)",
    ObligationId.INITIAL_DETERMINATION: "12 CFR 1005.11(c)(1)",
    ObligationId.PROVISIONAL_CREDIT: "12 CFR 1005.11(c)(2)(i)",
    ObligationId.PROVISIONAL_CREDIT_NOTICE: "12 CFR 1005.11(c)(2)(ii)",
    ObligationId.EXTENDED_INVESTIGATION: "12 CFR 1005.11(c)(2), (c)(3)(ii)",
    ObligationId.RESULT_REPORT: "12 CFR 1005.11(c)(1), (c)(2)(iv)",
    ObligationId.ERROR_CORRECTION: "12 CFR 1005.11(c)(1), (c)(2)(iii)",
}
_REG_Z_REFS: Final = {
    ObligationId.NOTICE_TIMELINESS: "12 CFR 1026.13(b)(1)",
    ObligationId.ACKNOWLEDGEMENT: "12 CFR 1026.13(c)(1)",
    ObligationId.BILLING_RESOLUTION: "12 CFR 1026.13(c)(2)",
}

_INITIAL_CONDITION: Final = "applies unless the investigation is extended with a provisional credit"
_CREDIT_CONDITION: Final = (
    "required only if the investigation is not completed within the initial period"
)
_EXTENDED_CONDITION: Final = (
    "available only if the initial period is not enough and the provisional credit "
    "conditions are met"
)
_COMPLETED_EARLY: Final = "investigation_completed_within_initial_period"
_CONFIRMATION_MISSING: Final = "written_confirmation_not_received"
_ON_BANK_CALENDAR: Final = "on_bank_calendar:"
_BANK_CALENDAR_NOTE: Final = (
    "Regulation E business-day dates are bank-calendar results (CPS-SOP-231); the institution's "
    "operating calendar is not verified, so compliance with them is undetermined except where a "
    "step fell within as many calendar days, which is on time under any calendar"
)
_KNOWN_NOTICE_TYPES: Final = frozenset({"oral", "written"})


def assess_case(
    database: CaseDatabase,
    case_id: str,
    *,
    calendar: FederalReserveCalendar,
    rules: RuleProvider,
    policy_as_of: date | None = None,
    internal_targets: Sequence[InternalTarget] = (),
) -> CaseDeadlineAssessment | None:
    """Assess one stored case, or ``None`` when there is no such case."""
    facts = database.get_case_facts(case_id)
    if facts is None:
        return None
    return assess_case_deadlines(
        facts,
        database.list_case_events(case_id),
        calendar=calendar,
        rules=rules,
        policy_as_of=policy_as_of,
        internal_targets=internal_targets,
    )


def assess_case_deadlines(
    facts: CaseFacts,
    events: Sequence[CaseEvent],
    *,
    calendar: FederalReserveCalendar,
    rules: RuleProvider,
    policy_as_of: date | None = None,
    internal_targets: Sequence[InternalTarget] = (),
) -> CaseDeadlineAssessment:
    resolved = resolve_as_of(
        explicit=policy_as_of,
        is_case_question=True,
        case_notice_date=facts.notice_date,
        today=date.min,  # never used: a case question does not default to today
    )
    as_of = resolved.as_of if isinstance(resolved, ResolvedAsOf) else None
    source = resolved.source if isinstance(resolved, ResolvedAsOf) else None

    coverage = _coverage(facts.regulation)
    obligations: tuple[Obligation, ...] = ()
    derived: DerivedFacts | None = None
    conflicts: tuple[FactConflict, ...] = ()
    provenance: RuleProvenance | None = None
    notes: list[str] = []

    if coverage is Coverage.LIMITED_NOT_ASSESSED:
        notes.append(
            "the case record marks limited Regulation E coverage, which this tool does not model"
        )
    elif coverage is Coverage.ASSESSED:
        is_reg_e = facts.regulation == "REG_E"
        refs = _REG_E_REFS if is_reg_e else _REG_Z_REFS
        if facts.notice_date is None or as_of is None:
            obligations = _all_insufficient(refs, missing=("notice_date",))
        elif facts.transaction_date and facts.notice_date < facts.transaction_date:
            obligations = _all_insufficient(
                refs, missing=("consistent_transaction_and_notice_dates",)
            )
        else:
            periods = rules.reg_e(as_of) if is_reg_e else rules.reg_z(as_of)
            if isinstance(periods, RuleUnavailable):
                obligations = _all_insufficient(
                    refs, reasons=(f"rules_unavailable:{periods.reason.value}",)
                )
            else:
                provenance = periods.provenance
                context = _Context(facts, events, calendar, facts.notice_date)
                if isinstance(periods, RegEPeriods):
                    obligations, derived, conflicts = _reg_e(context, periods)
                    if not calendar.operating_calendar_verified:
                        notes.append(_BANK_CALENDAR_NOTE)
                    if facts.account_type == "prepaid":
                        notes.append(
                            "prepaid account: the standard notice window assumes periodic "
                            "statements; 12 CFR 1005.18(e) modifies it otherwise"
                        )
                else:
                    obligations, derived, conflicts = _reg_z(context, periods)
                    if facts.notice_type != "written":
                        # Never copy stored text into a note: only the two known values.
                        recorded = (
                            facts.notice_type
                            if facts.notice_type in _KNOWN_NOTICE_TYPES
                            else "of unknown type"
                        )
                        notes.append(
                            f"the notice is recorded as {recorded}; "
                            "12 CFR 1026.13(b) defines a billing error notice as written"
                        )

    return CaseDeadlineAssessment(
        case_id=facts.case_id,
        coverage=coverage,
        policy_as_of=as_of,
        policy_as_of_source=source,
        notice_date=facts.notice_date,
        business_day_basis=(
            VERIFIED_BUSINESS_DAY_BASIS
            if calendar.operating_calendar_verified
            else BUSINESS_DAY_BASIS
        ),
        rule_provenance=provenance,
        derived=derived,
        conflicts=conflicts,
        obligations=obligations,
        internal_targets=tuple(
            _internal_target(t, as_of, facts.notice_date, calendar) for t in internal_targets
        ),
        notes=tuple(notes),
    )


def _coverage(regulation: str | None) -> Coverage:
    match regulation:
        case "REG_E" | "REG_Z":
            return Coverage.ASSESSED
        case "NOT_COVERED":
            return Coverage.NOT_COVERED
        case "REG_E_LIMITED":
            return Coverage.LIMITED_NOT_ASSESSED
        case _:
            return Coverage.UNKNOWN


def _all_insufficient(
    refs: dict[ObligationId, str],
    *,
    missing: tuple[str, ...] = (),
    reasons: tuple[str, ...] = (),
) -> tuple[Obligation, ...]:
    return tuple(
        Obligation(
            obligation=which,
            reg_ref=ref,
            status=ObligationStatus.INSUFFICIENT_EVIDENCE,
            due_date=None,
            missing_facts=missing,
            reasons=reasons,
        )
        for which, ref in refs.items()
    )


@dataclass(frozen=True, slots=True)
class _Context:
    facts: CaseFacts
    events: Sequence[CaseEvent]
    calendar: FederalReserveCalendar
    notice_date: date

    @property
    def verified(self) -> bool:
        return self.calendar.operating_calendar_verified

    def add_business_days(self, start: date, count: int) -> date | None:
        """``None`` when the calendar does not cover the count (never a weekday-only guess)."""
        try:
            return self.calendar.add_business_days(start, count)
        except CalendarCoverageError:
            return None

    def first_event(self, event_type: str, kind: NoticeKind | None = None) -> date | None:
        dates = [
            e.event_date
            for e in self.events
            if e.event_type == event_type and e.event_date is not None and e.notice_kind == kind
        ]
        return min(dates, default=None)


def _done(
    which: ObligationId,
    ref: str,
    due: date,
    *,
    basis: DueDateBasis,
    verified: bool = True,
    actual: date | None = None,
    condition: str | None = None,
    reasons: tuple[str, ...] = (),
    outer: date | None = None,
    certain_by: date | None = None,
) -> Obligation:
    """``certain_by``: a business-day period's start plus as many calendar days. A step done by
    then is on time whichever days the institution was open, because N business days are never
    shorter than N calendar days. Lateness cannot be certain without the operating calendar."""
    on_time = None if actual is None else actual <= due
    bank_calendar = basis is DueDateBasis.BANK_CALENDAR
    met = on_time
    if bank_calendar and not verified:
        proven = actual is not None and certain_by is not None and actual <= certain_by
        met = True if proven else None
    return Obligation(
        obligation=which,
        reg_ref=ref,
        status=ObligationStatus.COMPUTED,
        due_date=due,
        actual_date=actual,
        basis=basis,
        met=met,
        met_by_bank_calendar=on_time if bank_calendar else None,
        condition=condition,
        reasons=reasons,
        outer_limit_date=outer,
    )


def _status(
    which: ObligationId,
    ref: str,
    status: ObligationStatus,
    *,
    reasons: tuple[str, ...] = (),
    missing: tuple[str, ...] = (),
    actual: date | None = None,
    outer: date | None = None,
) -> Obligation:
    return Obligation(
        obligation=which,
        reg_ref=ref,
        status=status,
        due_date=None,
        actual_date=actual,
        reasons=reasons,
        missing_facts=missing,
        outer_limit_date=outer,
    )


def _missing(
    which: ObligationId,
    ref: str,
    *missing: str,
    reasons: tuple[str, ...] = (),
    actual: date | None = None,
    outer: date | None = None,
) -> Obligation:
    return _status(
        which,
        ref,
        ObligationStatus.INSUFFICIENT_EVIDENCE,
        missing=missing,
        reasons=reasons,
        actual=actual,
        outer=outer,
    )


def _not_applicable(
    which: ObligationId, ref: str, reason: str, *, actual: date | None = None
) -> Obligation:
    return _status(which, ref, ObligationStatus.NOT_APPLICABLE, reasons=(reason,), actual=actual)


def _timeliness(context: _Context, ref: str, window_days: int) -> tuple[Obligation, bool | None]:
    which = ObligationId.NOTICE_TIMELINESS
    sent = context.facts.statement_sent_date
    if sent is None:
        return _missing(which, ref, "statement_sent_date"), None
    last_timely_day = sent + timedelta(days=window_days)
    if context.facts.transaction_date and sent < context.facts.transaction_date:
        return _missing(which, ref, "consistent_statement_and_transaction_dates"), None
    item = _done(
        which,
        ref,
        last_timely_day,
        basis=DueDateBasis.CALENDAR_DAYS,
        actual=context.notice_date,
    )
    return item, context.notice_date <= last_timely_day


def _conflicts(
    pairs: Sequence[tuple[str, bool | int | None, bool | int | None]],
) -> tuple[FactConflict, ...]:
    return tuple(
        FactConflict(field=name, recorded=recorded, derived=derived)
        for name, recorded, derived in pairs
        if recorded is not None and derived is not None and recorded != derived
    )


def _new_account(facts: CaseFacts, window_days: int) -> tuple[bool | None, tuple[str, ...]]:
    """Whether the transfer was within the window after the first deposit, else what is missing."""
    transfer, deposit = facts.transaction_date, facts.first_deposit_date
    if transfer is None or deposit is None:
        missing = tuple(
            name
            for name, value in (("transaction_date", transfer), ("first_deposit_date", deposit))
            if value is None
        )
        return None, missing
    if transfer < deposit:
        return None, ("consistent_first_deposit_and_transaction_dates",)
    return (transfer - deposit).days <= window_days, ()


def _reg_e(
    context: _Context, rule: RegEPeriods
) -> tuple[tuple[Obligation, ...], DerivedFacts, tuple[FactConflict, ...]]:
    facts, refs, notice = context.facts, _REG_E_REFS, context.notice_date

    new_account, new_account_missing = _new_account(facts, rule.new_account_window_days)
    channel, country = facts.transaction_channel, facts.transaction_country
    point_of_sale = None if channel is None else channel == "POS"
    foreign = None if country is None else country != "US"
    conditions = (new_account, point_of_sale, foreign)

    initial_days: int | None = None
    if new_account is not None:
        initial_days = rule.new_account_business_days if new_account else rule.initial_business_days
    extended_days: int | None = None
    if any(c is True for c in conditions):
        extended_days = rule.special_extended_calendar_days
    elif all(c is False for c in conditions):
        extended_days = rule.extended_calendar_days

    if facts.account_type == "prepaid" and not facts.statements:
        which = ObligationId.NOTICE_TIMELINESS
        timeliness, timely = _missing(which, refs[which], "periodic_statements"), None
    else:
        timeliness, timely = _timeliness(
            context, refs[ObligationId.NOTICE_TIMELINESS], rule.notice_window_days
        )
    initial_due = None if initial_days is None else context.add_business_days(notice, initial_days)
    confirmation, confirmation_missing = _written_confirmation(context, rule)

    obligations = (
        timeliness,
        confirmation,
        _initial_determination(context, initial_days, initial_due, new_account_missing),
        _provisional_credit(
            context, rule, initial_days, initial_due, new_account_missing, confirmation_missing
        ),
        _credit_notice(context, rule),
        _extended_investigation(context, extended_days, initial_due, new_account_missing),
        _result_report(context, rule),
        _error_correction(context, rule),
    )
    derived = DerivedFacts(
        new_account=new_account,
        point_of_sale=point_of_sale,
        foreign_initiated=foreign,
        timely_notice=timely,
    )
    conflicts = _conflicts(
        (
            ("new_account", facts.recorded_new_account, new_account),
            ("point_of_sale", facts.recorded_point_of_sale, point_of_sale),
            ("foreign_initiated", facts.recorded_foreign_initiated, foreign),
            ("timely_notice", facts.recorded_timely_notice, timely),
            (
                "initial_period_business_days",
                facts.recorded_initial_period_business_days,
                initial_days,
            ),
            (
                "extended_period_calendar_days",
                facts.recorded_extended_period_calendar_days,
                extended_days,
            ),
        )
    )
    return obligations, derived, conflicts


def _confirmation_due(context: _Context, rule: RegEPeriods) -> date | None:
    return context.add_business_days(context.notice_date, rule.written_confirmation_business_days)


def _written_confirmation(context: _Context, rule: RegEPeriods) -> tuple[Obligation, str | None]:
    """The obligation, and what the provisional-credit exception (A) can say about it.

    The second value is ``"not_received"`` (closed case, nothing ever received),
    ``"received_late"`` (after the bank-calendar date), ``"pending"`` (an open case with no
    receipt yet), a missing fact name, or ``None`` (no exception).
    """
    facts = context.facts
    which = ObligationId.WRITTEN_CONFIRMATION
    ref = _REG_E_REFS[which]
    received = facts.written_confirmation_received_date
    if facts.written_confirmation_requested is None:
        return (
            _missing(which, ref, "written_confirmation_requested"),
            "written_confirmation_requested",
        )
    if not facts.written_confirmation_requested:
        return _not_applicable(which, ref, "written_confirmation_not_requested"), None
    if facts.notice_type is None:
        return _missing(which, ref, "notice_type", actual=received), "notice_type"
    if facts.notice_type != "oral":
        return (
            _not_applicable(which, ref, "written_notice_needs_no_confirmation", actual=received),
            None,
        )
    due = _confirmation_due(context, rule)
    if due is None:
        return _missing(which, ref, "calendar_coverage", actual=received), "calendar_coverage"
    item = _done(
        which,
        ref,
        due,
        basis=DueDateBasis.BANK_CALENDAR,
        verified=context.verified,
        actual=received,
        certain_by=context.notice_date + timedelta(days=rule.written_confirmation_business_days),
    )
    if received is not None:
        return item, None if received <= due else "received_late"
    return item, "not_received" if facts.status == "closed" else "pending"


def _initial_determination(
    context: _Context,
    initial_days: int | None,
    due: date | None,
    new_account_missing: tuple[str, ...],
) -> Obligation:
    which = ObligationId.INITIAL_DETERMINATION
    ref = _REG_E_REFS[which]
    actual = context.facts.determination_date
    if initial_days is None:
        return _missing(which, ref, *new_account_missing, actual=actual)
    if due is None:
        return _missing(which, ref, "calendar_coverage", actual=actual)
    return _done(
        which,
        ref,
        due,
        basis=DueDateBasis.BANK_CALENDAR,
        verified=context.verified,
        actual=actual,
        condition=_INITIAL_CONDITION,
        certain_by=context.notice_date + timedelta(days=initial_days),
    )


def _provisional_credit(
    context: _Context,
    rule: RegEPeriods,
    initial_days: int | None,
    due: date | None,
    new_account_missing: tuple[str, ...],
    confirmation: str | None,
) -> Obligation:
    facts = context.facts
    which = ObligationId.PROVISIONAL_CREDIT
    ref = _REG_E_REFS[which]
    actual = facts.provisional_credit_date
    if initial_days is None:
        return _missing(which, ref, *new_account_missing, actual=actual)
    if due is None:
        return _missing(which, ref, "calendar_coverage", actual=actual)
    determined = facts.determination_date
    completed_early = determined is not None and determined <= due
    # Never received does not depend on how days are counted.
    if confirmation == "not_received":
        return _not_applicable(which, ref, _CONFIRMATION_MISSING, actual=actual)
    if context.verified and completed_early:
        return _not_applicable(which, ref, _COMPLETED_EARLY, actual=actual)
    if context.verified and confirmation == "received_late":
        return _not_applicable(which, ref, _CONFIRMATION_MISSING, actual=actual)
    if confirmation not in (None, "pending", "received_late"):
        return _missing(which, ref, confirmation, actual=actual)
    if facts.account_type is None:
        return _missing(which, ref, "account_type", actual=actual)
    if facts.account_type not in _NON_SECURITIES_ACCOUNTS:
        return _missing(
            which,
            ref,
            "account_type",
            reasons=("regulation_t_exception_not_assessed",),
            actual=actual,
        )
    reasons: list[str] = []
    if initial_days == rule.new_account_business_days:
        reasons.append("new_account")
    if confirmation == "pending":
        reasons.append("written_confirmation_pending")
    if completed_early:
        reasons.append(_ON_BANK_CALENDAR + _COMPLETED_EARLY)
    if confirmation == "received_late":
        reasons.append(_ON_BANK_CALENDAR + _CONFIRMATION_MISSING)
    if actual is None and determined is not None and not completed_early:
        reasons.append("no_provisional_credit_recorded")
    return _done(
        which,
        ref,
        due,
        basis=DueDateBasis.BANK_CALENDAR,
        verified=context.verified,
        actual=actual,
        condition=_CREDIT_CONDITION,
        reasons=tuple(reasons),
        certain_by=context.notice_date + timedelta(days=initial_days),
    )


def _credit_notice(context: _Context, rule: RegEPeriods) -> Obligation:
    which = ObligationId.PROVISIONAL_CREDIT_NOTICE
    ref = _REG_E_REFS[which]
    credited = context.facts.provisional_credit_date
    if credited is None:
        return _status(
            which,
            ref,
            ObligationStatus.NOT_YET_TRIGGERED,
            reasons=("no_provisional_credit_recorded",),
        )
    sent = context.first_event("NOTICE_SENT", NoticeKind.PROVISIONAL_CREDIT)
    due = context.add_business_days(credited, rule.provisional_credit_notice_business_days)
    if due is None:
        return _missing(which, ref, "calendar_coverage", actual=sent)
    return _done(
        which,
        ref,
        due,
        basis=DueDateBasis.BANK_CALENDAR,
        verified=context.verified,
        actual=sent,
        certain_by=credited + timedelta(days=rule.provisional_credit_notice_business_days),
    )


def _extended_investigation(
    context: _Context,
    extended_days: int | None,
    initial_due: date | None,
    new_account_missing: tuple[str, ...],
) -> Obligation:
    facts = context.facts
    which = ObligationId.EXTENDED_INVESTIGATION
    ref = _REG_E_REFS[which]
    determined = facts.determination_date
    if extended_days is None:
        unknown = [
            name
            for name, value in (
                ("transaction_channel", facts.transaction_channel),
                ("transaction_country", facts.transaction_country),
            )
            if value is None
        ]
        return _missing(which, ref, *new_account_missing, *unknown, actual=determined)
    completed_early = (
        determined is not None and initial_due is not None and determined <= initial_due
    )
    if completed_early and context.verified:
        return _not_applicable(which, ref, _COMPLETED_EARLY, actual=determined)
    due = context.notice_date + timedelta(days=extended_days)  # calendar days: never rolled
    return _done(
        which,
        ref,
        due,
        basis=DueDateBasis.CALENDAR_DAYS,
        actual=determined,
        condition=_EXTENDED_CONDITION,
        reasons=(_ON_BANK_CALENDAR + _COMPLETED_EARLY,) if completed_early else (),
    )


def _without_determination(context: _Context, which: ObligationId) -> Obligation:
    ref = _REG_E_REFS[which]
    if context.facts.status == "closed":
        return _missing(which, ref, "determination_date")
    return _status(
        which,
        ref,
        ObligationStatus.NOT_YET_TRIGGERED,
        reasons=("no_determination_recorded",),
    )


def _result_report(context: _Context, rule: RegEPeriods) -> Obligation:
    which = ObligationId.RESULT_REPORT
    ref = _REG_E_REFS[which]
    determined = context.facts.determination_date
    if determined is None:
        return _without_determination(context, which)
    sent = context.first_event("NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    due = context.add_business_days(determined, rule.report_results_business_days)
    if due is None:
        return _missing(which, ref, "calendar_coverage", actual=sent)
    return _done(
        which,
        ref,
        due,
        basis=DueDateBasis.BANK_CALENDAR,
        verified=context.verified,
        actual=sent,
        certain_by=determined + timedelta(days=rule.report_results_business_days),
    )


def _error_correction(context: _Context, rule: RegEPeriods) -> Obligation:
    which = ObligationId.ERROR_CORRECTION
    ref = _REG_E_REFS[which]
    determined = context.facts.determination_date
    if determined is None:
        return _without_determination(context, which)
    if context.facts.determination is None:
        return _missing(which, ref, "determination")
    if context.facts.determination != "ERROR_FOUND":
        return _not_applicable(which, ref, "no_error_found")
    due = context.add_business_days(determined, rule.correction_business_days)
    if due is None:
        return _missing(which, ref, "calendar_coverage")
    return _done(which, ref, due, basis=DueDateBasis.BANK_CALENDAR, verified=context.verified)


def _reg_z(
    context: _Context, rule: RegZPeriods
) -> tuple[tuple[Obligation, ...], DerivedFacts, tuple[FactConflict, ...]]:
    timeliness, timely = _timeliness(
        context, _REG_Z_REFS[ObligationId.NOTICE_TIMELINESS], rule.notice_window_days
    )
    obligations = (
        timeliness,
        _acknowledgement(context, rule),
        _billing_resolution(context, rule),
    )
    derived = DerivedFacts(
        new_account=None, point_of_sale=None, foreign_initiated=None, timely_notice=timely
    )
    conflicts = _conflicts((("timely_notice", context.facts.recorded_timely_notice, timely),))
    return obligations, derived, conflicts


def _acknowledgement(context: _Context, rule: RegZPeriods) -> Obligation:
    which = ObligationId.ACKNOWLEDGEMENT
    ref = _REG_Z_REFS[which]
    due = context.notice_date + timedelta(days=rule.acknowledgement_days)
    sent = context.first_event("ACKNOWLEDGEMENT_SENT")
    resolved = context.first_event("NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    if resolved is not None and resolved <= due:
        return _not_applicable(which, ref, "resolved_within_acknowledgement_period", actual=sent)
    return _done(which, ref, due, basis=DueDateBasis.CALENDAR_DAYS, actual=sent)


def _billing_resolution(context: _Context, rule: RegZPeriods) -> Obligation:
    """The end of the last of ``resolution_cycles`` complete cycles after the cycle of receipt.

    A cycle is ``(previous closing date, closing date]``, so a notice received on a closing date
    belongs to the cycle that closes. The remainder of that cycle is not a complete cycle. The
    result is capped at the maximum number of days, using only actual statement closing dates.
    """
    which = ObligationId.BILLING_RESOLUTION
    ref = _REG_Z_REFS[which]
    notice = context.notice_date
    outer = notice + timedelta(days=rule.resolution_max_days)
    resolved = context.first_event("NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)

    closings = sorted(s.period_end for s in context.facts.statements)
    after = [c for c in closings if c >= notice]
    needed = rule.resolution_cycles + 1  # the cycle of receipt, then the complete cycles
    if len(after) < needed:
        return _missing(which, ref, "statement_cycles", actual=resolved, outer=outer)

    before = [c for c in closings if c < notice]
    series = before[-1:] + after[:needed]
    starts_late = (after[0] - notice).days > MAX_CYCLE_DAYS
    if starts_late or any(
        (later - earlier).days > MAX_CYCLE_DAYS
        for earlier, later in zip(series, series[1:], strict=False)
    ):
        return _missing(
            which,
            ref,
            "statement_cycles",
            reasons=("statement_cycle_gap",),
            actual=resolved,
            outer=outer,
        )

    by_cycles = after[needed - 1]
    reasons: list[str] = []
    if by_cycles <= outer:
        reasons.append("billing_cycles_bind")
    if outer <= by_cycles:
        reasons.append("ninety_day_maximum_binds")
    return _done(
        which,
        ref,
        min(by_cycles, outer),
        basis=DueDateBasis.STATEMENT_CYCLES,
        actual=resolved,
        reasons=tuple(reasons),
        outer=outer,
    )


def _internal_target(
    target: InternalTarget,
    as_of: date | None,
    notice_date: date | None,
    calendar: FederalReserveCalendar,
) -> InternalTargetResult:
    decision = target.eligibility
    due: date | None = None
    if as_of is None or notice_date is None:
        reason = "notice_date_missing"
    elif decision.version_key != version_key(target.doc_id, target.version):
        reason = "decision_mismatch"
    elif not decision.eligible:
        reason = decision.reason.value
    elif decision.as_of != as_of:
        reason = "decision_date_mismatch"
    else:
        try:
            due = calendar.add_business_days(notice_date, target.business_days)
            reason = "established"
        except CalendarCoverageError:
            reason = "calendar_not_covered"
    return InternalTargetResult(
        label=target.label,
        status=TargetStatus.REJECTED if due is None else TargetStatus.ACCEPTED,
        due_date=due,
        doc_id=target.doc_id,
        version=target.version,
        reason=reason,
    )
