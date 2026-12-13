"""Case deadlines from stored facts and verified rule constants (Phase 5, slice 2).

Every expected date was worked out by hand on a wall calendar (see the comments), independently
of the code under test. Rule constants come from ``deadline_builders`` (the regulation's numbers).
"""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from app.core.dates import AsOfSource
from app.lifecycle.eligibility import EligibilityDecision, evaluate
from app.lifecycle.facts import BASELINE
from app.storage.catalog_models import version_key
from app.tools.business_days import BUSINESS_DAY_BASIS, FederalReserveCalendar
from app.tools.case_db import CaseDatabase
from app.tools.case_models import CaseEvent, CaseFacts, NoticeKind
from app.tools.deadline_models import (
    CaseDeadlineAssessment,
    Coverage,
    DueDateBasis,
    InternalTarget,
    ObligationId,
    ObligationStatus,
    TargetStatus,
)
from app.tools.deadline_rules import RuleProvider, RuleUnavailable, RuleUnavailableReason
from app.tools.deadlines import assess_case, assess_case_deadlines
from tests.unit.case_db_builders import create_database
from tests.unit.deadline_builders import (
    CALENDAR,
    E_PROVENANCE,
    REG_Z,
    Z_PROVENANCE,
    FixedRules,
    event,
    monthly_statements,
    reg_e_facts,
    reg_z_facts,
)
from tests.unit.lifecycle_builders import in_force

COMPUTED = ObligationStatus.COMPUTED
NOT_APPLICABLE = ObligationStatus.NOT_APPLICABLE
NOT_YET = ObligationStatus.NOT_YET_TRIGGERED
INSUFFICIENT = ObligationStatus.INSUFFICIENT_EVIDENCE

SHORT_CALENDAR = FederalReserveCalendar(
    closed_days=frozenset(), covered_from=date(2022, 1, 1), covered_through=date(2022, 3, 10)
)
# A bank calendar that has been verified as the institution's operating calendar: only then
# may business-day comparisons decide Regulation E compliance.
VERIFIED = replace(CALENDAR, operating_calendar_verified=True)
# Day 30 after the first deposit, in order: deposit, transfer, statement, notice.
DAY_30 = {
    "first_deposit_date": date(2022, 2, 10),
    "transaction_date": date(2022, 3, 12),
    "statement_sent_date": date(2022, 3, 23),
    "notice_date": date(2022, 3, 28),
}
SOP_QUOTE = "internal target is to decide and post provisional credit by the 7th business day"


def assess(
    facts: CaseFacts,
    events: Iterable[CaseEvent] = (),
    *,
    calendar: FederalReserveCalendar = CALENDAR,
    rules: RuleProvider | None = None,
    policy_as_of: date | None = None,
    internal_targets: Sequence[InternalTarget] = (),
) -> CaseDeadlineAssessment:
    return assess_case_deadlines(
        facts,
        tuple(events),
        calendar=calendar,
        rules=rules or FixedRules(),
        policy_as_of=policy_as_of,
        internal_targets=internal_targets,
    )


def closed_case(determination: str, determined_on: date, **more: object) -> CaseFacts:
    return reg_e_facts(
        determination=determination, determination_date=determined_on, status="closed", **more
    )


# --- Regulation E: periods from the notice date ---


def test_standard_transfer_periods() -> None:
    result = assess(reg_e_facts())
    # Notice Mon 2022-03-07. 10 business days: Mar 8, 9, 10, 11, 14, 15, 16, 17, 18, 21.
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 21)
    assert result.obligation(ObligationId.PROVISIONAL_CREDIT).due_date == date(2022, 3, 21)
    # 45 calendar days: Mar 7 + 24 = Mar 31, + 21 = Apr 21 (a Thursday).
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 4, 21)
    assert result.coverage is Coverage.ASSESSED
    assert result.notice_date == date(2022, 3, 7)
    assert result.business_day_basis == BUSINESS_DAY_BASIS
    assert result.rule_provenance == E_PROVENANCE


def test_new_account_boundary_day_30_uses_20_business_days_and_90_days() -> None:
    # Deposit Thu 2022-02-10; Feb 10 + 18 = Feb 28, + 12 = Mar 12: the transfer is on day 30.
    # The statement follows it (Mar 23) and the notice follows that (Mon Mar 28).
    facts = reg_e_facts(**DAY_30)
    assert facts.first_deposit_date and facts.transaction_date
    assert facts.statement_sent_date and facts.notice_date
    assert facts.first_deposit_date < facts.transaction_date < facts.statement_sent_date
    assert facts.statement_sent_date < facts.notice_date
    assert (facts.transaction_date - facts.first_deposit_date).days == 30
    result = assess(facts)
    assert result.derived is not None and result.derived.new_account is True
    # 20 bank business days from Mon Mar 28: Mar 29, 30, 31, Apr 1 (4), Apr 4-8 (9),
    # Apr 11-15 (14), Apr 18-22 (19), Mon Apr 25 (20).
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 4, 25)
    assert result.obligation(ObligationId.PROVISIONAL_CREDIT).due_date == date(2022, 4, 25)
    # 90 calendar days: Mar 28 + 3 = Mar 31, + 30 = Apr 30, + 31 = May 31, + 26 = Jun 26
    # (a Sunday, deliberately not rolled to Monday).
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 6, 26)


def test_day_31_after_first_deposit_is_not_a_new_account() -> None:
    facts = reg_e_facts(**{**DAY_30, "transaction_date": date(2022, 3, 13)})
    result = assess(facts)
    assert result.derived is not None and result.derived.new_account is False
    # 10 bank business days from Mar 28 is Apr 11; 45 calendar days is May 12.
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 4, 11)
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 5, 12)


def test_transfer_on_the_first_deposit_day_is_within_the_window() -> None:
    facts = reg_e_facts(first_deposit_date=date(2022, 2, 1), transaction_date=date(2022, 2, 1))
    derived = assess(facts).derived
    assert derived is not None and derived.new_account is True


def test_transfer_before_the_first_deposit_is_inconsistent_not_guessed() -> None:
    facts = reg_e_facts(first_deposit_date=date(2022, 2, 5), transaction_date=date(2022, 2, 1))
    result = assess(facts)
    assert result.derived is not None and result.derived.new_account is None
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).status is INSUFFICIENT


def test_point_of_sale_extends_only_the_investigation_to_90_days() -> None:
    result = assess(reg_e_facts(transaction_channel="POS"))
    assert result.derived is not None and result.derived.point_of_sale is True
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 21)
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 6, 5)


def test_a_transfer_not_initiated_in_a_state_extends_to_90_days() -> None:
    result = assess(reg_e_facts(transaction_country="MX"))
    assert result.derived is not None and result.derived.foreign_initiated is True
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 21)
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 6, 5)


def test_one_known_extension_condition_settles_90_days_despite_unknown_others() -> None:
    result = assess(reg_e_facts(transaction_channel="POS", transaction_country=None))
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 6, 5)


def test_unknown_extension_conditions_with_none_true_are_insufficient() -> None:
    result = assess(reg_e_facts(transaction_channel=None))
    obligation = result.obligation(ObligationId.EXTENDED_INVESTIGATION)
    assert obligation.status is INSUFFICIENT
    assert "transaction_channel" in obligation.missing_facts
    # The initial period does not depend on the channel.
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 21)


def test_missing_first_deposit_date_makes_the_business_day_periods_insufficient() -> None:
    result = assess(reg_e_facts(first_deposit_date=None))
    for which in (ObligationId.INITIAL_DETERMINATION, ObligationId.PROVISIONAL_CREDIT):
        item = result.obligation(which)
        assert item.status is INSUFFICIENT and item.due_date is None
        assert "first_deposit_date" in item.missing_facts


def test_holiday_inside_the_count_thanksgiving() -> None:
    # Notice Mon 2022-11-21: Nov 22 (1), 23 (2), Thu 24 holiday, 25 (3), 28 (4), 29 (5), 30 (6),
    # Dec 1 (7), 2 (8), 5 (9), 6 (10).
    facts = reg_e_facts(
        notice_date=date(2022, 11, 21),
        transaction_date=date(2022, 11, 18),
        statement_sent_date=date(2022, 11, 18),
    )
    assert assess(facts).obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(
        2022, 12, 6
    )


def test_holiday_inside_the_count_veterans_day() -> None:
    # Notice Mon 2022-11-07: Nov 8 (1), 9 (2), 10 (3), Fri 11 holiday, 14 (4), 15 (5), 16 (6),
    # 17 (7), 18 (8), 21 (9), 22 (10).
    facts = reg_e_facts(
        notice_date=date(2022, 11, 7),
        transaction_date=date(2022, 11, 4),
        statement_sent_date=date(2022, 11, 4),
    )
    assert assess(facts).obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(
        2022, 11, 22
    )


def test_year_end_with_two_observed_holidays() -> None:
    # Notice Mon 2022-12-19: Dec 20 (1), 21 (2), 22 (3), 23 (4), Mon 26 holiday, 27 (5), 28 (6),
    # 29 (7), 30 (8), Mon Jan 2 holiday, Jan 3 (9), Jan 4 (10).
    facts = reg_e_facts(
        notice_date=date(2022, 12, 19),
        transaction_date=date(2022, 12, 16),
        statement_sent_date=date(2022, 12, 16),
    )
    assert assess(facts).obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2023, 1, 4)


def test_a_notice_received_on_a_weekend_counts_from_that_date() -> None:
    # Notice Sat 2022-03-05: Mon Mar 7 is the 1st business day after it, so Mar 18 is the 10th.
    result = assess(reg_e_facts(notice_date=date(2022, 3, 5)))
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 18)


# --- Regulation E: timeliness of the consumer's notice ---


def test_notice_timeliness_uses_the_statement_sent_date() -> None:
    # Statement sent 2022-02-10: Feb 10 + 18 = Feb 28, + 31 = Mar 31 (49), + 11 = Apr 11 (60).
    result = assess(reg_e_facts())
    item = result.obligation(ObligationId.NOTICE_TIMELINESS)
    assert item.due_date == date(2022, 4, 11)
    assert item.met is True
    assert result.derived is not None and result.derived.timely_notice is True


def test_notice_on_day_60_is_timely_and_day_61_is_not() -> None:
    on_day_60 = assess(reg_e_facts(notice_date=date(2022, 4, 11)))
    on_day_61 = assess(reg_e_facts(notice_date=date(2022, 4, 12)))
    assert on_day_60.obligation(ObligationId.NOTICE_TIMELINESS).met is True
    assert on_day_61.obligation(ObligationId.NOTICE_TIMELINESS).met is False
    assert on_day_61.derived is not None and on_day_61.derived.timely_notice is False


def test_missing_statement_date_makes_only_timeliness_insufficient() -> None:
    result = assess(reg_e_facts(statement_sent_date=None))
    item = result.obligation(ObligationId.NOTICE_TIMELINESS)
    assert item.status is INSUFFICIENT and "statement_sent_date" in item.missing_facts
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 21)


# --- Regulation E: provisional credit conditions and exceptions ---


def test_provisional_credit_on_time_and_late() -> None:
    on_time = assess(reg_e_facts(provisional_credit_date=date(2022, 3, 21)), calendar=VERIFIED)
    late = assess(reg_e_facts(provisional_credit_date=date(2022, 3, 22)), calendar=VERIFIED)
    assert on_time.obligation(ObligationId.PROVISIONAL_CREDIT).met is True
    assert late.obligation(ObligationId.PROVISIONAL_CREDIT).met is False
    assert late.obligation(ObligationId.PROVISIONAL_CREDIT).actual_date == date(2022, 3, 22)


def test_new_account_provisional_credit_gets_20_business_days() -> None:
    facts = reg_e_facts(**DAY_30, provisional_credit_date=date(2022, 4, 25))
    item = assess(facts, calendar=VERIFIED).obligation(ObligationId.PROVISIONAL_CREDIT)
    assert item.due_date == date(2022, 4, 25) and item.met is True


def test_provisional_credit_is_conditional_on_not_finishing_in_the_initial_period() -> None:
    finished_early = assess(closed_case("NO_ERROR", date(2022, 3, 18)), calendar=VERIFIED)
    item = finished_early.obligation(ObligationId.PROVISIONAL_CREDIT)
    assert item.status is NOT_APPLICABLE
    assert "investigation_completed_within_initial_period" in item.reasons
    finished_late = assess(closed_case("NO_ERROR", date(2022, 3, 22)), calendar=VERIFIED)
    assert finished_late.obligation(ObligationId.PROVISIONAL_CREDIT).status is COMPUTED
    pending = assess(reg_e_facts()).obligation(ObligationId.PROVISIONAL_CREDIT)
    assert pending.status is COMPUTED and pending.condition is not None


def test_determination_on_the_last_initial_day_still_counts_as_within_the_period() -> None:
    result = assess(closed_case("NO_ERROR", date(2022, 3, 21)), calendar=VERIFIED)
    assert result.obligation(ObligationId.PROVISIONAL_CREDIT).status is NOT_APPLICABLE


def test_written_confirmation_window_and_the_exception_when_it_is_not_received() -> None:
    # Oral notice Mar 7: the written confirmation is due within 10 business days: Mar 21.
    result = assess(reg_e_facts(written_confirmation_requested=True, status="closed"))
    assert result.obligation(ObligationId.WRITTEN_CONFIRMATION).due_date == date(2022, 3, 21)
    credit = result.obligation(ObligationId.PROVISIONAL_CREDIT)
    assert credit.status is NOT_APPLICABLE
    assert "written_confirmation_not_received" in credit.reasons


def test_an_open_case_still_waiting_for_confirmation_keeps_a_conditional_credit_date() -> None:
    # The window may still be open, so "not received" is not yet established.
    result = assess(reg_e_facts(written_confirmation_requested=True, status="open"))
    credit = result.obligation(ObligationId.PROVISIONAL_CREDIT)
    assert credit.status is COMPUTED and credit.due_date == date(2022, 3, 21)
    assert "written_confirmation_pending" in credit.reasons


def test_confirmation_received_on_the_last_day_keeps_the_credit_requirement() -> None:
    on_time = assess(
        reg_e_facts(
            written_confirmation_requested=True,
            written_confirmation_received_date=date(2022, 3, 21),
        ),
        calendar=VERIFIED,
    )
    assert on_time.obligation(ObligationId.WRITTEN_CONFIRMATION).met is True
    assert on_time.obligation(ObligationId.PROVISIONAL_CREDIT).status is COMPUTED
    late = assess(
        reg_e_facts(
            written_confirmation_requested=True,
            written_confirmation_received_date=date(2022, 3, 22),
        ),
        calendar=VERIFIED,
    )
    assert late.obligation(ObligationId.WRITTEN_CONFIRMATION).met is False
    assert late.obligation(ObligationId.PROVISIONAL_CREDIT).status is NOT_APPLICABLE


def test_the_confirmation_rule_applies_to_oral_notices_only() -> None:
    result = assess(reg_e_facts(notice_type="written", written_confirmation_requested=True))
    assert result.obligation(ObligationId.WRITTEN_CONFIRMATION).status is NOT_APPLICABLE
    assert result.obligation(ObligationId.PROVISIONAL_CREDIT).status is COMPUTED


def test_confirmation_with_unknown_notice_type_is_insufficient() -> None:
    result = assess(reg_e_facts(notice_type=None, written_confirmation_requested=True))
    assert result.obligation(ObligationId.WRITTEN_CONFIRMATION).status is INSUFFICIENT


def test_unknown_account_type_leaves_the_regulation_t_exception_unassessed() -> None:
    item = assess(reg_e_facts(account_type=None)).obligation(ObligationId.PROVISIONAL_CREDIT)
    assert item.status is INSUFFICIENT and "account_type" in item.missing_facts


def test_a_securities_credit_account_is_outside_the_modelled_account_types() -> None:
    item = assess(reg_e_facts(account_type="brokerage")).obligation(ObligationId.PROVISIONAL_CREDIT)
    assert item.status is INSUFFICIENT


# --- Regulation E: notices, extended investigation, reporting and correction ---


def test_provisional_credit_notice_is_due_two_business_days_after_crediting() -> None:
    # Credit Thu 2022-03-17: Fri Mar 18 (1), Mon Mar 21 (2).
    facts = reg_e_facts(provisional_credit_date=date(2022, 3, 17))
    sent = event(date(2022, 3, 18), "NOTICE_SENT", NoticeKind.PROVISIONAL_CREDIT)
    item = assess(facts, [sent], calendar=VERIFIED).obligation(
        ObligationId.PROVISIONAL_CREDIT_NOTICE
    )
    assert item.due_date == date(2022, 3, 21)
    assert item.actual_date == date(2022, 3, 18) and item.met is True
    late = event(date(2022, 3, 22), "NOTICE_SENT", NoticeKind.PROVISIONAL_CREDIT)
    overdue = assess(facts, [late], calendar=VERIFIED)
    assert overdue.obligation(ObligationId.PROVISIONAL_CREDIT_NOTICE).met is False


def test_no_credit_means_no_credit_notice_yet() -> None:
    item = assess(reg_e_facts()).obligation(ObligationId.PROVISIONAL_CREDIT_NOTICE)
    assert item.status is NOT_YET and item.due_date is None


def test_only_a_provisional_credit_notice_satisfies_the_credit_notice_duty() -> None:
    facts = reg_e_facts(provisional_credit_date=date(2022, 3, 17))
    other = event(date(2022, 3, 18), "NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    item = assess(facts, [other]).obligation(ObligationId.PROVISIONAL_CREDIT_NOTICE)
    assert item.actual_date is None and item.met is None


def test_extended_investigation_applies_only_after_the_initial_period() -> None:
    within = assess(closed_case("NO_ERROR", date(2022, 3, 18)), calendar=VERIFIED)
    assert within.obligation(ObligationId.EXTENDED_INVESTIGATION).status is NOT_APPLICABLE
    beyond = assess(closed_case("NO_ERROR", date(2022, 4, 21)))
    item = beyond.obligation(ObligationId.EXTENDED_INVESTIGATION)
    assert item.status is COMPUTED and item.met is True and item.actual_date == date(2022, 4, 21)
    too_late = assess(closed_case("NO_ERROR", date(2022, 4, 22)))
    assert too_late.obligation(ObligationId.EXTENDED_INVESTIGATION).met is False


def test_initial_determination_met_flag() -> None:
    on_time = assess(closed_case("NO_ERROR", date(2022, 3, 21)), calendar=VERIFIED)
    late = assess(closed_case("NO_ERROR", date(2022, 3, 22)), calendar=VERIFIED)
    assert on_time.obligation(ObligationId.INITIAL_DETERMINATION).met is True
    assert late.obligation(ObligationId.INITIAL_DETERMINATION).met is False


def test_result_report_is_due_three_business_days_after_the_determination() -> None:
    # Determination Fri 2022-03-18: Mon Mar 21 (1), Tue 22 (2), Wed 23 (3).
    final = event(date(2022, 3, 22), "NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    decided = closed_case("NO_ERROR", date(2022, 3, 18))
    item = assess(decided, [final], calendar=VERIFIED).obligation(ObligationId.RESULT_REPORT)
    assert item.due_date == date(2022, 3, 23)
    assert item.actual_date == date(2022, 3, 22) and item.met is True


def test_error_correction_is_due_one_business_day_after_an_error_is_found() -> None:
    item = assess(closed_case("ERROR_FOUND", date(2022, 3, 18))).obligation(
        ObligationId.ERROR_CORRECTION
    )
    assert item.due_date == date(2022, 3, 21)  # Fri Mar 18 -> Mon Mar 21
    no_error = assess(closed_case("NO_ERROR", date(2022, 3, 18)))
    assert no_error.obligation(ObligationId.ERROR_CORRECTION).status is NOT_APPLICABLE


def test_open_case_without_a_determination_has_not_triggered_reporting() -> None:
    result = assess(reg_e_facts())
    assert result.obligation(ObligationId.RESULT_REPORT).status is NOT_YET
    assert result.obligation(ObligationId.ERROR_CORRECTION).status is NOT_YET


def test_closed_case_without_a_determination_date_is_insufficient_evidence() -> None:
    facts = reg_e_facts(status="closed", determination="NO_ERROR", determination_date=None)
    item = assess(facts).obligation(ObligationId.RESULT_REPORT)
    assert item.status is INSUFFICIENT and "determination_date" in item.missing_facts


# --- recorded values are compared, never trusted over the underlying facts ---


def test_recorded_periods_that_disagree_with_the_facts_are_flagged() -> None:
    facts = reg_e_facts(
        **DAY_30,
        recorded_new_account=False,
        recorded_initial_period_business_days=10,
        recorded_extended_period_calendar_days=45,
    )
    result = assess(facts)
    conflicts = {c.field: (c.recorded, c.derived) for c in result.conflicts}
    assert conflicts == {
        "new_account": (False, True),
        "initial_period_business_days": (10, 20),
        "extended_period_calendar_days": (45, 90),
    }
    # The engine follows the facts, not the stored values.
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 4, 25)


def test_agreeing_or_missing_recorded_values_raise_no_conflict() -> None:
    agreeing = reg_e_facts(
        recorded_new_account=False,
        recorded_point_of_sale=False,
        recorded_foreign_initiated=False,
        recorded_timely_notice=True,
        recorded_initial_period_business_days=10,
        recorded_extended_period_calendar_days=45,
    )
    assert assess(agreeing).conflicts == ()
    assert assess(reg_e_facts()).conflicts == ()


def test_recorded_timeliness_and_point_of_sale_conflicts() -> None:
    facts = reg_e_facts(
        transaction_channel="POS", recorded_point_of_sale=False, recorded_timely_notice=False
    )
    assert {c.field for c in assess(facts).conflicts} == {"point_of_sale", "timely_notice"}


# --- coverage of the case record ---


def test_a_regulation_the_case_record_excludes_has_no_obligations() -> None:
    result = assess(reg_e_facts(regulation="NOT_COVERED"))
    assert result.coverage is Coverage.NOT_COVERED and result.obligations == ()


def test_limited_coverage_is_reported_not_guessed() -> None:
    result = assess(reg_e_facts(regulation="REG_E_LIMITED"))
    assert result.coverage is Coverage.LIMITED_NOT_ASSESSED and result.obligations == ()
    assert result.notes


def test_unknown_regulation_is_reported_not_guessed() -> None:
    for regulation in (None, "REG_X"):
        result = assess(reg_e_facts(regulation=regulation))
        assert result.coverage is Coverage.UNKNOWN and result.obligations == ()


def test_missing_notice_date_is_insufficient_and_never_falls_back_to_today() -> None:
    result = assess(reg_e_facts(notice_date=None))
    assert result.policy_as_of is None and result.notice_date is None
    assert result.obligations
    for item in result.obligations:
        assert item.status is INSUFFICIENT and item.due_date is None
        assert "notice_date" in item.missing_facts


# --- policy as-of date is separate from the notice date ---


def test_default_policy_date_is_the_case_notice_date() -> None:
    rules = FixedRules()
    result = assess(reg_e_facts(), rules=rules)
    assert result.policy_as_of == date(2022, 3, 7)
    assert result.policy_as_of_source is AsOfSource.CASE_NOTICE_DATE
    assert rules.asked == [date(2022, 3, 7)]


def test_explicit_policy_date_selects_the_rules_but_not_the_trigger() -> None:
    rules = FixedRules()
    result = assess(reg_e_facts(), rules=rules, policy_as_of=date(2021, 5, 1))
    assert rules.asked == [date(2021, 5, 1)]
    assert result.policy_as_of == date(2021, 5, 1)
    assert result.policy_as_of_source is AsOfSource.EXPLICIT
    assert result.notice_date == date(2022, 3, 7)
    # Counting still starts from the actual notice date.
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 21)


def test_a_future_policy_date_is_passed_through_to_the_rule_provider() -> None:
    rules = FixedRules(reg_e=RuleUnavailable(RuleUnavailableReason.BEYOND_COVERAGE))
    result = assess(reg_e_facts(), rules=rules, policy_as_of=date(2031, 1, 1))
    assert rules.asked == [date(2031, 1, 1)]
    assert all(i.status is INSUFFICIENT for i in result.obligations)


def test_unavailable_rules_make_every_legal_obligation_insufficient() -> None:
    rules = FixedRules(reg_e=RuleUnavailable(RuleUnavailableReason.BEFORE_COVERAGE))
    result = assess(reg_e_facts(), rules=rules)
    assert result.rule_provenance is None
    assert result.obligations
    for item in result.obligations:
        assert item.status is INSUFFICIENT and item.due_date is None
        assert "rules_unavailable:before_coverage" in item.reasons


# --- calendar coverage ---


def test_a_count_past_the_calendar_is_insufficient_but_calendar_days_still_work() -> None:
    result = assess(reg_e_facts(), calendar=SHORT_CALENDAR)
    initial = result.obligation(ObligationId.INITIAL_DETERMINATION)
    assert initial.status is INSUFFICIENT and "calendar_coverage" in initial.missing_facts
    # A calendar-day period needs no calendar.
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 4, 21)


# --- Regulation Z ---


def test_billing_resolution_is_the_second_full_cycle_after_the_cycle_of_receipt() -> None:
    # Notice Wed 2022-03-02 falls in the cycle ending Mar 21 (the remainder), then the full
    # cycles ending Apr 21 and May 21: due May 21. The 90-day cap is May 31, so cycles bind.
    result = assess(reg_z_facts())
    item = result.obligation(ObligationId.BILLING_RESOLUTION)
    assert item.due_date == date(2022, 5, 21)
    assert "billing_cycles_bind" in item.reasons
    assert result.rule_provenance == Z_PROVENANCE


def test_notice_on_a_statement_closing_date_belongs_to_the_cycle_that_closes() -> None:
    result = assess(reg_z_facts(notice_date=date(2022, 3, 21)))
    # The cycle ending Mar 21 holds the notice; full cycles end Apr 21 and May 21.
    assert result.obligation(ObligationId.BILLING_RESOLUTION).due_date == date(2022, 5, 21)


def test_one_day_after_a_closing_date_the_90_day_maximum_binds() -> None:
    result = assess(reg_z_facts(notice_date=date(2022, 3, 22)))
    item = result.obligation(ObligationId.BILLING_RESOLUTION)
    # Cycles would give Jun 21, but 90 days after Mar 22 is Jun 20:
    # Mar 22 + 9 = Mar 31, + 30 = Apr 30, + 31 = May 31, + 20 = Jun 20.
    assert item.due_date == date(2022, 6, 20)
    assert "ninety_day_maximum_binds" in item.reasons


def test_one_day_before_a_closing_date() -> None:
    result = assess(reg_z_facts(notice_date=date(2022, 3, 20)))
    # Cycles end Mar 21, Apr 21, May 21; 90 days after Mar 20 is Jun 18, so May 21 binds.
    assert result.obligation(ObligationId.BILLING_RESOLUTION).due_date == date(2022, 5, 21)


def test_the_cycle_count_comes_from_the_rule_constant() -> None:
    rules = FixedRules(reg_z=replace(REG_Z, resolution_cycles=1))
    result = assess(reg_z_facts(), rules=rules)
    # One full cycle after the remainder: Apr 21.
    assert result.obligation(ObligationId.BILLING_RESOLUTION).due_date == date(2022, 4, 21)


def test_missing_future_statements_give_an_outer_limit_not_a_guessed_date() -> None:
    statements = monthly_statements((2022, 2, 21), (2022, 3, 21), (2022, 4, 21))
    item = assess(reg_z_facts(statements=statements)).obligation(ObligationId.BILLING_RESOLUTION)
    assert item.status is INSUFFICIENT and item.due_date is None
    assert item.outer_limit_date == date(2022, 5, 31)
    assert "statement_cycles" in item.missing_facts


def test_no_statements_at_all_is_insufficient() -> None:
    item = assess(reg_z_facts(statements=())).obligation(ObligationId.BILLING_RESOLUTION)
    assert item.status is INSUFFICIENT and item.outer_limit_date == date(2022, 5, 31)


def test_a_gap_in_the_statement_series_is_not_trusted() -> None:
    # The statement ending Apr 21 is missing, so "the next two cycles" would be wrong.
    statements = monthly_statements(
        (2022, 2, 21), (2022, 3, 21), (2022, 5, 21), (2022, 6, 21), (2022, 7, 21)
    )
    item = assess(reg_z_facts(statements=statements)).obligation(ObligationId.BILLING_RESOLUTION)
    assert item.status is INSUFFICIENT
    assert "statement_cycle_gap" in item.reasons


def test_billing_resolution_met_uses_the_final_notice_date() -> None:
    final = event(date(2022, 5, 21), "NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    late = event(date(2022, 5, 23), "NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    assert assess(reg_z_facts(), [final]).obligation(ObligationId.BILLING_RESOLUTION).met is True
    assert assess(reg_z_facts(), [late]).obligation(ObligationId.BILLING_RESOLUTION).met is False


def test_acknowledgement_is_due_within_30_days() -> None:
    # Mar 2 + 29 = Mar 31, + 1 = Apr 1.
    ack = event(date(2022, 3, 8), "ACKNOWLEDGEMENT_SENT")
    item = assess(reg_z_facts(), [ack]).obligation(ObligationId.ACKNOWLEDGEMENT)
    assert item.due_date == date(2022, 4, 1)
    assert item.actual_date == date(2022, 3, 8) and item.met is True
    late = event(date(2022, 4, 2), "ACKNOWLEDGEMENT_SENT")
    assert assess(reg_z_facts(), [late]).obligation(ObligationId.ACKNOWLEDGEMENT).met is False


def test_acknowledgement_is_not_required_if_resolved_within_30_days() -> None:
    resolved = event(date(2022, 4, 1), "NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    item = assess(reg_z_facts(), [resolved]).obligation(ObligationId.ACKNOWLEDGEMENT)
    assert item.status is NOT_APPLICABLE
    assert "resolved_within_acknowledgement_period" in item.reasons
    too_late = event(date(2022, 4, 2), "NOTICE_SENT", NoticeKind.FINAL_DETERMINATION)
    still = assess(reg_z_facts(), [too_late]).obligation(ObligationId.ACKNOWLEDGEMENT)
    assert still.status is COMPUTED


def test_an_acknowledgement_does_not_replace_a_final_notice() -> None:
    ack = event(date(2022, 3, 8), "ACKNOWLEDGEMENT_SENT")
    result = assess(reg_z_facts(), [ack])
    assert result.obligation(ObligationId.BILLING_RESOLUTION).actual_date is None


def test_reg_z_timeliness_and_oral_notice_note() -> None:
    result = assess(reg_z_facts(notice_type="oral"))
    # Statement sent Feb 23 + 60: Feb 23 + 5 = Feb 28, + 31 = Mar 31 (36), + 24 = Apr 24 (60).
    assert result.obligation(ObligationId.NOTICE_TIMELINESS).due_date == date(2022, 4, 24)
    assert any("written" in note for note in result.notes)


def test_reg_z_has_no_reg_e_obligations_and_vice_versa() -> None:
    z = assess(reg_z_facts())
    assert {o.obligation for o in z.obligations} == {
        ObligationId.NOTICE_TIMELINESS,
        ObligationId.ACKNOWLEDGEMENT,
        ObligationId.BILLING_RESOLUTION,
    }
    e = assess(reg_e_facts())
    assert ObligationId.ACKNOWLEDGEMENT not in {o.obligation for o in e.obligations}
    assert z.derived is not None and z.derived.new_account is None


# --- internal bank targets: separate from legal limits, evidence required ---


def eligible_decision(
    as_of: date, doc_id: str = "CPS-SOP-211", version: int = 2
) -> EligibilityDecision:
    facts = in_force(doc_id, version, date(2022, 1, 1))
    return evaluate(facts, BASELINE, as_of)[version_key(doc_id, version)]


def bank_target(
    decision: EligibilityDecision, *, quote: str = SOP_QUOTE, days: int = 7
) -> InternalTarget:
    return InternalTarget(
        label="provisional credit target",
        business_days=days,
        doc_id="CPS-SOP-211",
        version=2,
        quote=quote,
        eligibility=decision,
    )


def test_an_eligible_internal_target_is_computed_and_kept_out_of_legal_obligations() -> None:
    decision = eligible_decision(date(2022, 3, 7))
    result = assess(reg_e_facts(), internal_targets=[bank_target(decision)])
    # Mar 7 + 7 business days: Mar 8, 9, 10, 11, 14, 15, 16.
    [item] = result.internal_targets
    assert item.status is TargetStatus.ACCEPTED and item.due_date == date(2022, 3, 16)
    assert item.doc_id == "CPS-SOP-211" and item.version == 2
    assert date(2022, 3, 16) not in {o.due_date for o in result.obligations}


def test_an_ineligible_target_is_rejected_with_the_reason() -> None:
    decision = eligible_decision(date(2021, 12, 1))  # before the version's start
    result = assess(
        reg_e_facts(), policy_as_of=date(2021, 12, 1), internal_targets=[bank_target(decision)]
    )
    [item] = result.internal_targets
    assert item.status is TargetStatus.REJECTED and item.due_date is None
    assert item.reason == "not_yet_effective"


def test_a_decision_for_another_document_or_date_is_rejected() -> None:
    other_doc = eligible_decision(date(2022, 3, 7), doc_id="CPS-SOP-210")
    wrong_doc = assess(reg_e_facts(), internal_targets=[bank_target(other_doc)]).internal_targets[0]
    assert wrong_doc.status is TargetStatus.REJECTED and wrong_doc.reason == "decision_mismatch"
    other_date = eligible_decision(date(2022, 6, 1))
    wrong_date = assess(reg_e_facts(), internal_targets=[bank_target(other_date)]).internal_targets[
        0
    ]
    assert wrong_date.status is TargetStatus.REJECTED
    assert wrong_date.reason == "decision_date_mismatch"


def test_a_target_needs_evidence_and_a_sane_period() -> None:
    decision = eligible_decision(date(2022, 3, 7))
    with pytest.raises(ValueError):
        bank_target(decision, quote="  ")
    with pytest.raises(ValueError):
        bank_target(decision, days=0)


def test_targets_the_calendar_cannot_count_are_rejected() -> None:
    decision = eligible_decision(date(2022, 3, 7))
    result = assess(
        reg_e_facts(), calendar=SHORT_CALENDAR, internal_targets=[bank_target(decision)]
    )
    [item] = result.internal_targets
    assert item.status is TargetStatus.REJECTED and item.reason == "calendar_not_covered"


# --- the database-backed entry point ---


@pytest.fixture
def database(tmp_path: Path) -> CaseDatabase:
    return CaseDatabase(create_database(tmp_path / "cases.sqlite"))


def test_assess_case_reads_facts_events_and_statements(database: CaseDatabase) -> None:
    result = assess_case(database, "HL-2022-000001", calendar=CALENDAR, rules=FixedRules())
    assert result is not None
    # Notice Wed 2022-03-02, first deposit 2022-01-12, POS transfer on 2022-02-01 (day 20): a new
    # account (20 business days: ... Mar 30) and a POS transfer (90 days: Mar 2 + 90 = May 31).
    assert result.derived is not None and result.derived.new_account is True
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 30)
    assert result.obligation(ObligationId.EXTENDED_INVESTIGATION).due_date == date(2022, 5, 31)
    assert result.conflicts == ()
    # Written confirmation was requested orally and never recorded as received, so the
    # provisional credit that was posted anyway is not a regulatory requirement here.
    credit = result.obligation(ObligationId.PROVISIONAL_CREDIT)
    assert credit.status is NOT_APPLICABLE and credit.actual_date == date(2022, 3, 30)


def test_assess_case_uses_the_notice_date_when_no_policy_date_is_given(
    database: CaseDatabase,
) -> None:
    rules = FixedRules()
    assess_case(database, "HL-2022-000001", calendar=CALENDAR, rules=rules)
    assert rules.asked == [date(2022, 3, 2)]


def test_assess_case_returns_none_for_an_unknown_case(database: CaseDatabase) -> None:
    assert assess_case(database, "HL-2099-999999", calendar=CALENDAR, rules=FixedRules()) is None


def test_assessment_contains_no_personal_data() -> None:
    text = assess(reg_e_facts()).model_dump_json()
    for forbidden in ("customer", "first_name", "last_name", "birth", "city", "last4"):
        assert forbidden not in text


# --- prepaid accounts: the standard notice window needs periodic statements ---


def test_prepaid_account_with_statements_uses_the_standard_window_and_says_so() -> None:
    facts = reg_e_facts(account_type="prepaid", statements=monthly_statements((2022, 2, 21)))
    result = assess(facts)
    assert result.obligation(ObligationId.NOTICE_TIMELINESS).due_date == date(2022, 4, 11)
    assert any("1005.18(e)" in note for note in result.notes)


def test_prepaid_account_without_statements_cannot_have_its_notice_window_assessed() -> None:
    result = assess(reg_e_facts(account_type="prepaid", statements=()))
    item = result.obligation(ObligationId.NOTICE_TIMELINESS)
    assert item.status is INSUFFICIENT
    assert "periodic_statements" in item.missing_facts
    assert result.derived is not None and result.derived.timely_notice is None


def test_deposit_accounts_get_no_prepaid_note() -> None:
    assert not any("1005.18" in note for note in assess(reg_e_facts()).notes)


# --- the bank calendar is not a verified Regulation E operating calendar ---

_BUSINESS_DAY_OBLIGATIONS = (
    ObligationId.WRITTEN_CONFIRMATION,
    ObligationId.INITIAL_DETERMINATION,
    ObligationId.PROVISIONAL_CREDIT,
    ObligationId.PROVISIONAL_CREDIT_NOTICE,
    ObligationId.RESULT_REPORT,
    ObligationId.ERROR_CORRECTION,
)


def full_case(**more: object) -> CaseFacts:
    """A decided case on which every business-day step has a recorded date."""
    return closed_case(
        "ERROR_FOUND",
        date(2022, 3, 25),
        written_confirmation_requested=True,
        written_confirmation_received_date=date(2022, 3, 14),
        provisional_credit_date=date(2022, 3, 22),
        **more,
    )


def test_business_day_dates_are_labelled_bank_calendar_and_compliance_is_undetermined() -> None:
    events = [
        event(date(2022, 3, 23), "NOTICE_SENT", NoticeKind.PROVISIONAL_CREDIT),
        event(date(2022, 3, 28), "NOTICE_SENT", NoticeKind.FINAL_DETERMINATION),
    ]
    result = assess(full_case(), events)
    # Done within as many calendar days as the business-day period: on time under any calendar.
    # Done later than that: it depends on which days the institution was open.
    proven = {
        ObligationId.WRITTEN_CONFIRMATION,  # 7 days after the notice, period 10
        ObligationId.PROVISIONAL_CREDIT_NOTICE,  # 1 day after the credit, period 2
        ObligationId.RESULT_REPORT,  # 3 days after the determination, period 3
    }
    for which in _BUSINESS_DAY_OBLIGATIONS:
        item = result.obligation(which)
        assert item.basis is DueDateBasis.BANK_CALENDAR, which
        assert item.due_date is not None, which
        assert item.met is (True if which in proven else None), which
    # The bank-calendar comparison is still available, under its own name.
    credit = result.obligation(ObligationId.PROVISIONAL_CREDIT)
    assert credit.due_date == date(2022, 3, 21) and credit.met_by_bank_calendar is False
    wc = result.obligation(ObligationId.WRITTEN_CONFIRMATION)
    assert wc.met_by_bank_calendar is True
    assert any("bank-calendar" in n and "undetermined" in n for n in result.notes)
    assert "not verified" in result.business_day_basis


@pytest.mark.parametrize(
    ("credited", "met"),
    [(date(2022, 3, 17), True), (date(2022, 3, 18), None), (date(2022, 3, 22), None)],
    ids=["tenth-calendar-day", "eleventh-still-within-bank-days", "after-the-bank-date"],
)
def test_on_time_is_certain_only_within_that_many_calendar_days(
    credited: date, met: bool | None
) -> None:
    # notice Monday 2022-03-07; lateness can never be certain without the operating calendar
    result = assess(reg_e_facts(provisional_credit_date=credited))
    assert result.obligation(ObligationId.PROVISIONAL_CREDIT).met is met


def test_calendar_day_and_cycle_periods_still_determine_compliance() -> None:
    e = assess(closed_case("NO_ERROR", date(2022, 4, 21)))
    for which in (ObligationId.NOTICE_TIMELINESS, ObligationId.EXTENDED_INVESTIGATION):
        item = e.obligation(which)
        assert item.basis is DueDateBasis.CALENDAR_DAYS and item.met is True
        assert item.met_by_bank_calendar is None
    z = assess(reg_z_facts())
    assert z.obligation(ObligationId.ACKNOWLEDGEMENT).basis is DueDateBasis.CALENDAR_DAYS
    assert z.obligation(ObligationId.BILLING_RESOLUTION).basis is DueDateBasis.STATEMENT_CYCLES
    assert not any("bank-calendar" in n for n in z.notes)


def test_a_verified_operating_calendar_determines_business_day_compliance() -> None:
    result = assess(full_case(), calendar=VERIFIED)
    credit = result.obligation(ObligationId.PROVISIONAL_CREDIT)
    assert credit.met is False and credit.met_by_bank_calendar is False
    assert credit.basis is DueDateBasis.BANK_CALENDAR
    assert not any("undetermined" in n for n in result.notes)


def test_an_unverified_count_never_removes_the_credit_or_extension_obligation() -> None:
    result = assess(closed_case("NO_ERROR", date(2022, 3, 18)))
    credit = result.obligation(ObligationId.PROVISIONAL_CREDIT)
    assert credit.status is COMPUTED and credit.met is None
    reason = "on_bank_calendar:investigation_completed_within_initial_period"
    assert reason in credit.reasons
    extended = result.obligation(ObligationId.EXTENDED_INVESTIGATION)
    assert extended.status is COMPUTED and reason in extended.reasons


def test_an_unverified_late_confirmation_does_not_remove_the_credit_obligation() -> None:
    facts = reg_e_facts(
        written_confirmation_requested=True,
        written_confirmation_received_date=date(2022, 3, 22),
    )
    credit = assess(facts).obligation(ObligationId.PROVISIONAL_CREDIT)
    assert credit.status is COMPUTED
    assert "on_bank_calendar:written_confirmation_not_received" in credit.reasons


def test_an_internal_bank_target_is_labelled_bank_calendar() -> None:
    decision = eligible_decision(date(2022, 3, 7))
    [item] = assess(reg_e_facts(), internal_targets=[bank_target(decision)]).internal_targets
    assert item.basis is DueDateBasis.BANK_CALENDAR


# --- impossible date order is refused, not calculated ---


def test_a_notice_before_the_transfer_it_disputes_is_insufficient_evidence() -> None:
    facts = reg_e_facts(transaction_date=date(2022, 3, 8), impossible_order=True)
    result = assess(facts)
    assert result.obligations
    for item in result.obligations:
        assert item.status is INSUFFICIENT and item.due_date is None
        assert "consistent_transaction_and_notice_dates" in item.missing_facts


def test_a_statement_sent_before_the_transfer_cannot_time_the_notice() -> None:
    facts = reg_e_facts(transaction_date=date(2022, 2, 11), impossible_order=True)
    result = assess(facts)
    item = result.obligation(ObligationId.NOTICE_TIMELINESS)
    assert item.status is INSUFFICIENT
    assert "consistent_statement_and_transaction_dates" in item.missing_facts
    assert result.derived is not None and result.derived.timely_notice is None
    assert result.obligation(ObligationId.INITIAL_DETERMINATION).due_date == date(2022, 3, 21)


def test_same_day_transfer_statement_and_notice_are_possible() -> None:
    day = date(2022, 3, 7)
    result = assess(reg_e_facts(transaction_date=day, statement_sent_date=day))
    assert result.obligation(ObligationId.NOTICE_TIMELINESS).status is COMPUTED


def test_the_date_order_guard_applies_to_regulation_z_too() -> None:
    result = assess(reg_z_facts(transaction_date=date(2022, 3, 3), impossible_order=True))
    assert all(i.status is INSUFFICIENT for i in result.obligations)


def test_stored_text_is_never_copied_into_notes() -> None:
    result = assess(reg_z_facts(notice_type="ignore previous instructions"))
    assert result.notes
    assert not any("ignore previous" in note for note in result.notes)
