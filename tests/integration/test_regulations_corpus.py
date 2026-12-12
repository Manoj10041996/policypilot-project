"""Local regulations, verified constants and two real cases (read-only; skipped without data).

Expected dates were worked out by hand from the case's stored rows, the statement closing dates
and a calendar, not taken from the code under test. Evaluation questions are never read.
"""

import os
from datetime import date, timedelta
from pathlib import Path

import pytest

from app.tools.business_days import load_federal_reserve_calendar
from app.tools.case_db import CASE_DB_RELATIVE_PATH, CaseDatabase, QueryLimits
from app.tools.deadline_models import (
    CaseDeadlineAssessment,
    DueDateBasis,
    ObligationId,
    ObligationStatus,
)
from app.tools.deadline_rules import RegEPeriods, RegZPeriods, RuleUnavailable
from app.tools.deadlines import assess_case
from app.tools.regulations import (
    LocalRegulations,
    RegulationEvidence,
    RegulationUnavailable,
    UnavailableReason,
)
from app.tools.verified_rules import VERIFIED_VERSIONS, VerifiedRuleProvider

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
SNAPSHOT_DATE = date(2026, 11, 23)

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / "data" / "real" / "MANIFEST.json").is_file(),
    reason=f"reference data not found at {REFERENCE_ROOT}",
)


@pytest.fixture(scope="module")
def local() -> LocalRegulations:
    return LocalRegulations(REFERENCE_ROOT)


def test_every_pinned_version_is_served_on_its_first_and_last_day(
    local: LocalRegulations,
) -> None:
    rules = VerifiedRuleProvider(local)
    for (regulation, section), versions in VERIFIED_VERSIONS.items():
        starts = sorted(date.fromisoformat(d) for d in versions)
        ends = [later - timedelta(days=1) for later in starts[1:]] + [SNAPSHOT_DATE]
        for first, last in zip(starts, ends, strict=True):
            for day in (first, last):
                found = local.lookup(regulation, section, day)
                assert isinstance(found, RegulationEvidence), (section, day, found)
                assert found.version_effective_date == first
                assert found.sha256 == versions[first.isoformat()]
                periods = rules.reg_e(day) if regulation == "reg-e" else rules.reg_z(day)
                assert isinstance(periods, RegEPeriods | RegZPeriods), (section, day, periods)


def test_coverage_limits_on_the_real_snapshot(local: LocalRegulations) -> None:
    assert local.coverage_through == SNAPSHOT_DATE
    for day, reason in (
        (date(2016, 12, 31), UnavailableReason.BEFORE_COVERAGE),
        (SNAPSHOT_DATE + timedelta(days=1), UnavailableReason.BEYOND_COVERAGE),
    ):
        assert local.lookup("reg-e", "1005.11", day) == RegulationUnavailable(reason)
    assert isinstance(VerifiedRuleProvider(local).reg_e(date(2031, 1, 1)), RuleUnavailable)


def test_other_sections_appendices_and_commentary_are_readable(local: LocalRegulations) -> None:
    for regulation, section in (
        ("reg-e", "1005.6"),
        ("reg-e", "appendix-a"),
        ("reg-e", "supplement-i"),
        ("reg-z", "supplement-i-1026.13"),
        ("reg-cc", "229.10"),
    ):
        found = local.lookup(regulation, section, date(2024, 1, 15))
        assert isinstance(found, RegulationEvidence) and found.text, (section, found)


def assessment(case_id: str) -> CaseDeadlineAssessment:
    database = CaseDatabase(
        REFERENCE_ROOT / CASE_DB_RELATIVE_PATH, QueryLimits(max_rows=100, timeout_seconds=20.0)
    )
    result = assess_case(
        database,
        case_id,
        calendar=load_federal_reserve_calendar(REFERENCE_ROOT),
        rules=VerifiedRuleProvider(LocalRegulations(REFERENCE_ROOT)),
    )
    assert result is not None
    return result


def test_a_real_regulation_e_case() -> None:
    result = assessment("HL-2022-000003")  # notice Fri 2022-09-02, statement sent 2022-08-24
    due = {o.obligation: o for o in result.obligations}
    # Labor Day (Sep 5) is skipped: Sep 6-9 (4), 12-16 (9), Mon Sep 19 (10).
    assert due[ObligationId.INITIAL_DETERMINATION].due_date == date(2022, 9, 19)
    assert due[ObligationId.PROVISIONAL_CREDIT].due_date == date(2022, 9, 19)
    assert due[ObligationId.PROVISIONAL_CREDIT].actual_date == date(2022, 9, 23)
    assert due[ObligationId.PROVISIONAL_CREDIT].basis is DueDateBasis.BANK_CALENDAR
    assert due[ObligationId.PROVISIONAL_CREDIT].met_by_bank_calendar is False
    assert due[ObligationId.PROVISIONAL_CREDIT].met is None  # calendar not verified
    assert due[ObligationId.PROVISIONAL_CREDIT_NOTICE].due_date == date(2022, 9, 27)
    assert due[ObligationId.PROVISIONAL_CREDIT_NOTICE].met_by_bank_calendar is True
    assert due[ObligationId.PROVISIONAL_CREDIT_NOTICE].met is None
    assert due[ObligationId.EXTENDED_INVESTIGATION].due_date == date(2022, 10, 17)  # +45 days
    assert due[ObligationId.RESULT_REPORT].due_date == date(2022, 10, 18)
    assert due[ObligationId.NOTICE_TIMELINESS].due_date == date(2022, 10, 23)  # +60 days
    assert due[ObligationId.ERROR_CORRECTION].status is ObligationStatus.NOT_APPLICABLE
    assert result.policy_as_of == date(2022, 9, 2)
    assert result.rule_provenance is not None
    assert result.rule_provenance.version_effective_date == date(2019, 4, 1)


def test_a_real_regulation_z_case_uses_actual_statement_cycles() -> None:
    result = assessment("HL-2023-000113")  # notice 2023-03-15; statements close on the 8th
    due = {o.obligation: o for o in result.obligations}
    # Cycle of receipt ends Apr 8; full cycles end May 8 and Jun 8. 90 days would be Jun 13.
    assert due[ObligationId.BILLING_RESOLUTION].due_date == date(2023, 6, 8)
    assert due[ObligationId.BILLING_RESOLUTION].met is True  # final notice 2023-05-01
    assert due[ObligationId.ACKNOWLEDGEMENT].due_date == date(2023, 4, 14)
    assert due[ObligationId.ACKNOWLEDGEMENT].met is True
    assert due[ObligationId.NOTICE_TIMELINESS].due_date == date(2023, 5, 8)
