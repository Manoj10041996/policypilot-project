"""Deadline questions that state their own facts instead of naming a case.

Expected dates are counted by hand on the 2022 Federal Reserve calendar of
``deadline_builders``; the periods are the regulation's numbers written there.
"""

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.agent.plan import Route, plan_question
from app.schemas.answer import RefusalReason, ToolName
from app.schemas.query import AskRequest
from app.tools.scenario_deadlines import ScenarioKind, parse_scenario
from tests.unit.agent_builders import FixtureServices, ask

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

RECEIVED = "A notice of error was received on Wednesday, March 2, 2022."
CREDIT = f"{RECEIVED} By what date must we finish investigating or give provisional credit?"
EXTENDED = "What is the latest date to finish an extended investigation?"
STATEMENT = "The statement was mailed on January 10, 2022 and the customer reported it on "


@pytest.fixture
def services(tmp_path: Path) -> FixtureServices:
    return FixtureServices(tmp_path)


def answer(services: FixtureServices, question: str, **fields: Any) -> Any:
    return ask(services, question, today=date(2022, 6, 1), **fields)


# --- reading the question ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        (CREDIT, ScenarioKind.INITIAL),
        (f"{RECEIVED} {EXTENDED}", ScenarioKind.EXTENDED),
        (f"{RECEIVED} What is the 10-business-day deadline?", ScenarioKind.BUSINESS_DAYS),
        (f"{STATEMENT}2022-03-11. Is the notice timely?", ScenarioKind.TIMELINESS),
    ],
)
def test_the_kind_of_calculation_is_read_from_the_question(
    question: str, kind: ScenarioKind
) -> None:
    scenario = parse_scenario(question)
    assert scenario is not None and scenario.kind is kind
    assert plan_question(AskRequest(question=question)).route is Route.CALCULATION


@pytest.mark.parametrize(
    "question",
    [
        "How many business days does the bank have to post provisional credit?",
        "What was the provisional credit deadline under the procedure on June 1, 2022?",
        "Claims received after March 2, 2022: what is the provisional credit deadline?",
        "As of March 2, 2022, what is the 10-business-day deadline?",
        f"{RECEIVED} Who must be told?",
        f"{RECEIVED} It was reported on March 9, 2022. By what date is provisional credit due?",
        "A notice was received on February 30, 2022. What is the 10-business-day deadline?",
        "A billing error notice was received on March 2, 2022. By what date is provisional "
        "credit due on this credit card?",
    ],
    ids=[
        "no-date",
        "policy-date",
        "after",
        "as-of",
        "no-calculation",
        "two-notices",
        "no-day",
        "credit-card-has-no-provisional-credit",
    ],
)
def test_anything_ambiguous_is_left_to_the_other_routes(question: str) -> None:
    assert parse_scenario(question) is None


def test_a_case_number_still_uses_the_case_record() -> None:
    planned = plan_question(AskRequest(question=CREDIT, case_id="HL-2022-000001"))
    assert planned.route is Route.DEADLINE


# --- computing and answering ---------------------------------------------------------------


def test_the_initial_period_is_ten_bank_days_after_the_notice(services: FixtureServices) -> None:
    response = answer(services, CREDIT)
    assert not response.refused
    assert "2022-03-16" in response.answer  # 3,4,7,8,9,10,11,14,15,16 March
    assert "2022-03-30" in response.answer  # the 20-day date, stated as the new-account case
    assert response.reg_refs == ("12 CFR 1005.11(c)(1)", "12 CFR 1005.11(c)(2)(i)")
    assert {t.tool for t in response.tool_evidence} == {
        ToolName.DEADLINE_CALCULATOR,
        ToolName.REGULATION_LOOKUP,
    }
    assert "within 10 business days of receiving a notice of error" in response.answer
    assert "Federal Reserve" in response.answer and response.citations == ()
    assert services.model.calls == []  # no model is involved


def test_holidays_are_skipped_and_named(services: FixtureServices) -> None:
    response = answer(
        services,
        "A notice of error was received on Monday, November 21, 2022. "
        "What is the 10-business-day deadline?",
    )
    assert "2022-12-06" in response.answer and "2022-11-24" in response.answer


@pytest.mark.parametrize(
    ("detail", "present", "absent"),
    [
        ("This was a point-of-sale purchase.", ["2022-05-31"], ["2022-04-16"]),
        (
            "This was not a point-of-sale purchase, not a foreign one and not a new account.",
            ["2022-04-16"],
            ["2022-05-31"],
        ),
        ("", ["2022-04-16", "2022-05-31"], []),
    ],
    ids=["point-of-sale-90", "ordinary-45", "unstated-both"],
)
def test_the_extended_period_depends_on_what_the_question_states(
    services: FixtureServices, detail: str, present: list[str], absent: list[str]
) -> None:
    response = answer(services, f"{RECEIVED} {detail} {EXTENDED}")
    computed = response.answer.split("Governing text")[0]
    assert all(day in computed for day in present), computed
    assert not any(day in computed for day in absent), computed


@pytest.mark.parametrize(
    ("reported", "verdict"), [("2022-03-11", "is timely"), ("2022-03-12", "is not timely")]
)
def test_the_sixty_day_window_runs_from_the_statement(
    services: FixtureServices, reported: str, verdict: str
) -> None:
    response = answer(services, f"{STATEMENT}{reported}. Is the notice timely?")
    assert "2022-03-11" in response.answer and verdict in response.answer
    assert response.reg_refs == ("12 CFR 1005.11(b)(1)(i)",)


def test_a_credit_card_notice_is_read_under_regulation_z(services: FixtureServices) -> None:
    response = answer(
        services,
        "A credit card statement was mailed on January 10, 2022 and the customer reported a "
        "billing error on March 11, 2022. Is it timely?",
    )
    assert response.reg_refs == ("12 CFR 1026.13(b)(1)",) and "is timely" in response.answer


def test_an_explicit_date_selects_the_rules(services: FixtureServices) -> None:
    response = answer(services, CREDIT, as_of="2018-06-01")
    assert (str(response.as_of), response.as_of_source) == ("2018-06-01", "explicit")
    assert "2022-03-16" in response.answer


@pytest.mark.parametrize(
    ("question", "fields", "expected"),
    [
        (
            "A notice of error was received on Friday, March 2, 2022. "
            "What is the 10-business-day deadline?",
            {},
            "Wednesday",
        ),
        (
            "A notice of error was received on March 2, 2030. What is the 10-business-day "
            "deadline?",
            {},
            "calendar",
        ),
        (CREDIT, {"as_of": "2001-01-01"}, "rules"),
        (f"{STATEMENT}2022-01-05. Is the notice timely?", {}, "before the statement"),
    ],
    ids=["wrong-weekday", "uncovered-year", "no-rules-then", "report-before-statement"],
)
def test_what_cannot_be_established_is_refused(
    services: FixtureServices, question: str, fields: dict[str, Any], expected: str
) -> None:
    response = answer(services, question, **fields)
    assert (response.refused, response.refusal_reason) == (True, RefusalReason.MISSING_EVIDENCE)
    assert expected in response.answer


@pytest.mark.parametrize(("reported", "lead"), [("2022-03-11", "Yes."), ("2022-03-12", "No.")])
def test_a_stated_timeliness_question_starts_with_the_answer(
    services: FixtureServices, reported: str, lead: str
) -> None:
    response = answer(services, f"{STATEMENT}{reported}. Is the notice timely?")
    assert response.answer.startswith(lead)
