"""Hand-built inputs for the deadline tests: a 2022-2023 calendar, rule constants, case facts.

The holidays are the real Federal Reserve closures for 2022 and 2023 so expected dates can be
worked out by hand from a wall calendar. Rule constants are the regulation's numbers written out
independently of the code under test.
"""

from datetime import date, timedelta

from app.tools.business_days import FederalReserveCalendar
from app.tools.case_models import CaseEvent, CaseFacts, NoticeKind, StatementRecord
from app.tools.deadline_rules import (
    RegEPeriods,
    RegZPeriods,
    RuleProvenance,
    RuleUnavailable,
)

CLOSED_2022_2023 = frozenset(
    {
        date(2022, 1, 17),  # Martin Luther King Jr. Day
        date(2022, 2, 21),  # Washington's Birthday
        date(2022, 5, 30),  # Memorial Day
        date(2022, 6, 20),  # Juneteenth, observed (19th is a Sunday)
        date(2022, 7, 4),
        date(2022, 9, 5),  # Labor Day
        date(2022, 10, 10),  # Columbus Day
        date(2022, 11, 11),  # Veterans Day (Friday)
        date(2022, 11, 24),  # Thanksgiving
        date(2022, 12, 26),  # Christmas, observed
        date(2023, 1, 2),  # New Year's Day, observed
        date(2023, 1, 16),  # Martin Luther King Jr. Day
    }
)
CALENDAR = FederalReserveCalendar(
    closed_days=CLOSED_2022_2023,
    covered_from=date(2022, 1, 1),
    covered_through=date(2023, 12, 31),
)

E_PROVENANCE = RuleProvenance("reg-e", "1005.11", date(2019, 4, 1), "e" * 64)
Z_PROVENANCE = RuleProvenance("reg-z", "1026.13", date(2019, 4, 1), "z" * 64)
REG_E = RegEPeriods(
    provenance=E_PROVENANCE,
    notice_window_days=60,
    written_confirmation_business_days=10,
    initial_business_days=10,
    new_account_business_days=20,
    extended_calendar_days=45,
    special_extended_calendar_days=90,
    new_account_window_days=30,
    provisional_credit_notice_business_days=2,
    report_results_business_days=3,
    correction_business_days=1,
)
REG_Z = RegZPeriods(
    provenance=Z_PROVENANCE,
    notice_window_days=60,
    acknowledgement_days=30,
    resolution_cycles=2,
    resolution_max_days=90,
)


class FixedRules:
    """A provider returning fixed constants, and recording the dates it was asked about."""

    def __init__(
        self,
        reg_e: RegEPeriods | RuleUnavailable = REG_E,
        reg_z: RegZPeriods | RuleUnavailable = REG_Z,
    ) -> None:
        self._reg_e = reg_e
        self._reg_z = reg_z
        self.asked: list[date] = []

    def reg_e(self, policy_as_of: date) -> RegEPeriods | RuleUnavailable:
        self.asked.append(policy_as_of)
        return self._reg_e

    def reg_z(self, policy_as_of: date) -> RegZPeriods | RuleUnavailable:
        self.asked.append(policy_as_of)
        return self._reg_z


def reg_e_facts(*, impossible_order: bool = False, **overrides: object) -> CaseFacts:
    """A Regulation E case: transfer 2022-02-01, statement 2022-02-10, notice Monday
    2022-03-07.

    A transfer must not follow the notice about it or the statement showing it; a test that
    needs such a record says ``impossible_order=True``.
    """
    base = CaseFacts(
        case_id="HL-2022-000010",
        notice_type="oral",
        notice_date=date(2022, 3, 7),
        statement_sent_date=date(2022, 2, 10),
        written_confirmation_requested=False,
        written_confirmation_received_date=None,
        claim_type="unauthorized",
        regulation="REG_E",
        coverage_note="Electronic fund transfer",
        amount=None,
        recorded_new_account=None,
        recorded_point_of_sale=None,
        recorded_foreign_initiated=None,
        recorded_timely_notice=None,
        recorded_initial_period_business_days=None,
        recorded_extended_period_calendar_days=None,
        provisional_credit_date=None,
        provisional_credit_amount=None,
        determination=None,
        determination_date=None,
        reversal_date=None,
        status="open",
        procedure_version=None,
        system_version=None,
        transaction_date=date(2022, 2, 1),
        transaction_channel="ACH",
        transaction_country="US",
        account_type="deposit",
        product="Everyday Checking",
        account_opened_date=date(2021, 5, 20),
        first_deposit_date=date(2021, 6, 1),
        statement_cycle_day=21,
        statements=(),
    )
    facts = base.model_copy(update=overrides)
    if not impossible_order and facts.transaction_date is not None:
        for later in (facts.notice_date, facts.statement_sent_date):
            assert later is None or facts.transaction_date <= later, (
                "test fixture: the transfer is after the notice or statement"
            )
    return facts


def monthly_statements(*period_ends: tuple[int, int, int]) -> tuple[StatementRecord, ...]:
    """Statements whose periods end on the given dates, each sent two days later."""
    return tuple(
        StatementRecord(period_end=date(*p), sent_date=date(*p) + timedelta(days=2))
        for p in period_ends
    )


def reg_z_facts(**overrides: object) -> CaseFacts:
    """A Regulation Z case on a card with statements ending on the 21st of each month."""
    statements = monthly_statements(
        (2022, 1, 21),
        (2022, 2, 21),
        (2022, 3, 21),
        (2022, 4, 21),
        (2022, 5, 21),
        (2022, 6, 21),
        (2022, 7, 21),
    )
    values: dict[str, object] = {
        "regulation": "REG_Z",
        "notice_type": "written",
        "notice_date": date(2022, 3, 2),
        "statement_sent_date": date(2022, 2, 23),
        "transaction_channel": "CARD_NOT_PRESENT",
        "account_type": "credit",
        "product": "Harborline Cash Rewards Visa",
        "first_deposit_date": None,
        "statements": statements,
    }
    values.update(overrides)
    return reg_e_facts(**values)


def event(when: date, event_type: str, notice_kind: NoticeKind | None = None) -> CaseEvent:
    return CaseEvent(event_date=when, event_type=event_type, notice_kind=notice_kind)
