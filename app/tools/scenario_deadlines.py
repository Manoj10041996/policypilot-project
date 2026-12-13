"""Deadlines for a question that states its own facts and names no case.

Code reads the dates and conditions from the question, and only when each date's role is plain;
anything else returns ``None`` and takes the ordinary routes. Periods come from the verified
regulation text in force on the policy date, never from the question, except an explicit
"N-business-day" count, which is calendar arithmetic. A condition the question does not state is
not assumed away: the other outcome is reported beside it.
"""

import re
from datetime import date, timedelta
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.tools.business_days import (
    BUSINESS_DAY_BASIS,
    CalendarCoverageError,
    FederalReserveCalendar,
)
from app.tools.deadline_models import DerivedFacts, ObligationId
from app.tools.deadline_rules import RegEPeriods, RuleProvenance, RuleProvider, RuleUnavailable


class ScenarioKind(StrEnum):
    TIMELINESS = "notice_timeliness"
    INITIAL = "initial_period"
    EXTENDED = "extended_period"
    BUSINESS_DAYS = "business_days"


class Scenario(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ScenarioKind
    notice_date: date
    statement_date: date | None = None
    business_days: int | None = None
    credit_card: bool = False  # read under Regulation Z
    point_of_sale: bool | None = None  # None: the question does not say
    foreign: bool | None = None
    new_account: bool | None = None
    weekday_error: str | None = None  # a stated weekday that does not fit its date


class ScenarioResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    findings: tuple[str, ...]
    met: bool | None = None  # a timeliness verdict, for a question that asks for one
    obligations: tuple[ObligationId, ...] = ()  # whose governing paragraphs apply
    derived: DerivedFacts | None = None
    reg_refs: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    provenance: RuleProvenance | None = None


class ScenarioRefusal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    message: str


# --- reading the question -----------------------------------------------------------------------

_WEEKDAYS: Final = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_MONTHS: Final = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_DATE: Final = re.compile(
    rf"(?:\b(?P<weekday>{'|'.join(_WEEKDAYS)}),?\s+)?"
    rf"(?:\b(?P<month>{'|'.join(_MONTHS)})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+"
    r"(?P<year>\d{4})\b|(?<![\d-])(?P<iso>\d{4}-\d{2}-\d{2})(?![\d-]))",
    re.IGNORECASE,
)
# A date is a fact of the scenario only when it is introduced as one ("received on ...").
_FACT_LEAD: Final = re.compile(
    r"\b(?:on|received|reported|submitted|mailed|sent|dated)\s+$", re.IGNORECASE
)
_STATEMENT: Final = re.compile(
    r"\bstatement\b[^.?!]{0,40}?\b(?:sent|mailed|transmitted|issued|dated)\b"
    r"|\b(?:sent|mailed|transmitted|issued)\b[^.?!]{0,30}?\bstatement\b",
    re.IGNORECASE,
)
_NOTICE: Final = re.compile(
    r"\b(?:report(?:s|ed)?|receiv(?:es|ed)|notif(?:y|ies|ied)|submit(?:s|ted)?|"
    r"disput(?:es|ed)|notice|claim|called|calls|wrote|writes)\b",
    re.IGNORECASE,
)
_TIMELY: Final = re.compile(r"\b(?:timely|in time|on time|late|too late)\b", re.IGNORECASE)
_EXTENDED: Final = re.compile(
    r"\bextended (?:investigation|period)\b|\bextend\w*\b[^.?!]{0,30}\binvestigation\b",
    re.IGNORECASE,
)
_BUSINESS_DAYS: Final = re.compile(r"\b(\d{1,2})[- ]business[- ]day", re.IGNORECASE)
_ASKS_WHEN: Final = re.compile(
    r"\b(?:by what date|what date|latest date|deadline|due|when|by when)\b", re.IGNORECASE
)
_PROVISIONAL: Final = re.compile(r"\bprovisional(?:ly)? credit", re.IGNORECASE)
_CREDIT_CARD: Final = re.compile(
    r"\bcredit[- ]card\b|\bbilling error\b|\breg(?:ulation)?\.? z\b|\b1026\b", re.IGNORECASE
)
_NEGATION: Final = re.compile(r"\b(?:not|no|non)[- ](?:(?:a|an|the)\s+)?$", re.IGNORECASE)
_POINT_OF_SALE: Final = re.compile(r"\bpoint[- ]of[- ]sale\b|\bPOS\b", re.IGNORECASE)
_FOREIGN: Final = re.compile(
    r"\bforeign\b|\binternational\b|\boutside the (?:united states|u\.?s\.?)", re.IGNORECASE
)
_NEW_ACCOUNT: Final = re.compile(r"\bnew account\b", re.IGNORECASE)


def _stated(pattern: re.Pattern[str], question: str) -> bool | None:
    found = pattern.search(question)
    if found is None:
        return None
    return _NEGATION.search(question[: found.start()]) is None


def parse_scenario(question: str) -> Scenario | None:
    statements: list[date] = []
    notices: list[date] = []
    weekday_error: str | None = None
    previous = 0
    for match in _DATE.finditer(question):
        lead = question[previous : match.start()]
        previous = match.end()
        if not _FACT_LEAD.search(lead):
            return None
        try:
            if match["iso"]:
                value = date.fromisoformat(match["iso"])
            else:
                month = [m.lower() for m in _MONTHS].index(match["month"].lower()) + 1
                value = date(int(match["year"]), month, int(match["day"]))
        except ValueError:
            return None
        if match["weekday"] and match["weekday"].lower() != _WEEKDAYS[value.weekday()].lower():
            weekday_error = (
                f"{value} is a {_WEEKDAYS[value.weekday()]}, not a "
                f"{match['weekday'].title()}. Please check the date."
            )
        if _STATEMENT.search(lead):
            statements.append(value)
        elif _NOTICE.search(lead):
            notices.append(value)
        else:
            return None
    if len(notices) != 1 or len(statements) > 1:
        return None

    credit_card = _CREDIT_CARD.search(question) is not None
    business = _BUSINESS_DAYS.search(question)
    if statements:
        kind = ScenarioKind.TIMELINESS if _TIMELY.search(question) else None
    elif not _ASKS_WHEN.search(question):
        kind = None
    elif credit_card:
        kind = None  # Regulation Z has no provisional credit or business-day investigation period
    elif _EXTENDED.search(question):
        kind = ScenarioKind.EXTENDED
    elif business:
        kind = ScenarioKind.BUSINESS_DAYS
    else:
        kind = ScenarioKind.INITIAL if _PROVISIONAL.search(question) else None
    if kind is None:
        return None
    return Scenario(
        kind=kind,
        notice_date=notices[0],
        statement_date=statements[0] if statements else None,
        business_days=int(business[1]) if business else None,
        credit_card=credit_card,
        point_of_sale=_stated(_POINT_OF_SALE, question),
        foreign=_stated(_FOREIGN, question),
        new_account=_stated(_NEW_ACCOUNT, question),
        weekday_error=weekday_error,
    )


# --- computing ----------------------------------------------------------------------------------

_BASIS_NOTE: Final = (
    f"Business days are counted from the day after the notice on the {BUSINESS_DAY_BASIS}."
)
_STATED_FACTS_NOTE: Final = (
    "Computed from the facts in your question, not from a case record. These are regulatory "
    "limits; Harborline's internal targets are not included."
)


def _holidays(calendar: FederalReserveCalendar, start: date, end: date) -> str:
    skipped = sorted(d for d in calendar.closed_days if start < d <= end and d.weekday() < 5)
    return f" Holidays skipped: {', '.join(map(str, skipped))}." if skipped else ""


def assess_scenario(
    scenario: Scenario,
    as_of: date,
    *,
    calendar: FederalReserveCalendar,
    rules: RuleProvider,
) -> ScenarioResult | ScenarioRefusal:
    if scenario.weekday_error:
        return ScenarioRefusal(message=scenario.weekday_error)
    periods = rules.reg_z(as_of) if scenario.credit_card else rules.reg_e(as_of)
    if isinstance(periods, RuleUnavailable):
        return ScenarioRefusal(
            message=f"No verified rules are available for {as_of} ({periods.reason.value})."
        )
    notice = scenario.notice_date

    if scenario.kind is ScenarioKind.TIMELINESS:
        statement = scenario.statement_date
        assert statement is not None
        if notice < statement:
            return ScenarioRefusal(message="The error is reported before the statement showing it.")
        last = statement + timedelta(days=periods.notice_window_days)
        verdict = "is timely" if notice <= last else "is not timely"
        regulation = "1026.13(b)(1)" if scenario.credit_card else "1005.11(b)(1)(i)"
        notes = [_STATED_FACTS_NOTE]
        if not scenario.credit_card:
            notes.append(
                "Read as a deposit-account (Regulation E) question. For a credit card, Regulation "
                "Z's window runs from the first statement that showed the error."
            )
        return ScenarioResult(
            met=notice <= last,
            findings=(
                f"The notice of {notice} {verdict}: the last timely day is {last}, "
                f"{periods.notice_window_days} calendar days after the statement of {statement}.",
            ),
            obligations=(ObligationId.NOTICE_TIMELINESS,),
            reg_refs=(f"12 CFR {regulation}",),
            notes=tuple(notes),
            provenance=periods.provenance,
        )

    assert isinstance(periods, RegEPeriods)
    try:
        return _business_periods(scenario, periods, calendar)
    except CalendarCoverageError:
        return ScenarioRefusal(message="The bank calendar does not cover these dates.")


def _business_periods(
    scenario: Scenario, periods: RegEPeriods, calendar: FederalReserveCalendar
) -> ScenarioResult | ScenarioRefusal:
    notice = scenario.notice_date

    def after(days: int) -> date:
        return calendar.add_business_days(notice, days)

    notes = [_STATED_FACTS_NOTE]

    if scenario.kind is ScenarioKind.BUSINESS_DAYS:
        count = scenario.business_days
        assert count is not None
        if count < 1:
            return ScenarioRefusal(message="A business-day count must be at least 1.")
        due = after(count)
        is_rule = count in (periods.initial_business_days, periods.new_account_business_days)
        return ScenarioResult(
            findings=(
                f"The {count}th business day after {notice} is {due}."
                f"{_holidays(calendar, notice, due)}",
            ),
            obligations=(ObligationId.INITIAL_DETERMINATION,) if is_rule else (),
            derived=_derived(new_account=count == periods.new_account_business_days),
            reg_refs=("12 CFR 1005.11(c)(1)",) if is_rule else (),
            notes=(_BASIS_NOTE, *notes),
            provenance=periods.provenance,
        )

    if scenario.kind is ScenarioKind.INITIAL:
        new = scenario.new_account is True
        days = periods.new_account_business_days if new else periods.initial_business_days
        due = after(days)
        findings = [
            f"By {due} ({days} business days after the notice of {notice}), finish the "
            f"investigation or provisionally credit the account.{_holidays(calendar, notice, due)}"
        ]
        if scenario.new_account is None:
            findings.append(
                f"If the transfer was within {periods.new_account_window_days} days of the "
                f"account's first deposit, the period is {periods.new_account_business_days} "
                f"business days instead: {after(periods.new_account_business_days)}."
            )
        return ScenarioResult(
            findings=tuple(findings),
            obligations=(ObligationId.INITIAL_DETERMINATION, ObligationId.PROVISIONAL_CREDIT),
            derived=_derived(new_account=new),
            reg_refs=("12 CFR 1005.11(c)(1)", "12 CFR 1005.11(c)(2)(i)"),
            notes=(_BASIS_NOTE, *notes),
            provenance=periods.provenance,
        )

    conditions = (scenario.point_of_sale, scenario.foreign, scenario.new_account)
    usual = notice + timedelta(days=periods.extended_calendar_days)
    longer = notice + timedelta(days=periods.special_extended_calendar_days)
    if any(c is True for c in conditions):
        findings = [
            f"The extended investigation must be completed by {longer} "
            f"({periods.special_extended_calendar_days} calendar days after {notice}), because "
            "the transfer is a point-of-sale, foreign-initiated or new-account one."
        ]
    elif all(c is False for c in conditions):
        findings = [
            f"The extended investigation must be completed by {usual} "
            f"({periods.extended_calendar_days} calendar days after {notice})."
        ]
    else:
        findings = [
            f"The extended investigation must be completed by {usual} "
            f"({periods.extended_calendar_days} calendar days after {notice}).",
            f"If the transfer was point-of-sale, started outside the United States or was within "
            f"{periods.new_account_window_days} days of the first deposit, the limit is {longer} "
            f"({periods.special_extended_calendar_days} days).",
        ]
    notes.append(
        "Extension is available only if the account was provisionally credited within the "
        "initial period, unless an exception applies."
    )
    return ScenarioResult(
        findings=tuple(findings),
        obligations=(ObligationId.EXTENDED_INVESTIGATION,),
        derived=_derived(
            new_account=scenario.new_account,
            point_of_sale=scenario.point_of_sale,
            foreign=scenario.foreign,
        ),
        reg_refs=("12 CFR 1005.11(c)(2)", "12 CFR 1005.11(c)(3)(ii)"),
        notes=tuple(notes),
        provenance=periods.provenance,
    )


def _derived(
    *, new_account: bool | None, point_of_sale: bool | None = None, foreign: bool | None = None
) -> DerivedFacts:
    return DerivedFacts(
        new_account=new_account,
        point_of_sale=point_of_sale,
        foreign_initiated=foreign,
        timely_notice=None,
    )
