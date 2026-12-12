"""Dated, integrity-checked regulation evidence and the verified rule constants (slice 3)."""

from datetime import date
from pathlib import Path

import pytest

from app.tools.deadline_rules import (
    RegEPeriods,
    RegZPeriods,
    RuleUnavailable,
    RuleUnavailableReason,
)
from app.tools.regulations import (
    ECFR_HISTORY_START,
    LocalRegulations,
    RegulationEvidence,
    RegulationSourceError,
    RegulationUnavailable,
    UnavailableReason,
)
from app.tools.verified_rules import VERIFIED_VERSIONS, VerifiedRuleProvider
from tests.unit.regulation_builders import REG_E_TEXT, Root, pins, standard_root


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return standard_root(tmp_path)


@pytest.fixture
def local(root: Path) -> LocalRegulations:
    return LocalRegulations(root)


def evidence(local: LocalRegulations, as_of: date, section: str = "1005.11") -> RegulationEvidence:
    result = local.lookup("reg-e", section, as_of)
    assert isinstance(result, RegulationEvidence), result
    return result


def reason(
    local: LocalRegulations, as_of: date, section: str = "1005.11", regulation: str = "reg-e"
) -> UnavailableReason:
    result = local.lookup(regulation, section, as_of)
    assert isinstance(result, RegulationUnavailable), result
    return result.reason


# --- choosing the version ---


def test_day_before_on_and_after_a_version_change(local: LocalRegulations) -> None:
    before = evidence(local, date(2019, 3, 31))
    on = evidence(local, date(2019, 4, 1))
    after = evidence(local, date(2019, 4, 2))
    assert before.version_effective_date == date(2017, 1, 1)
    assert before.next_version_date == date(2019, 4, 1)
    assert before.text.startswith("OLD TEXT")
    assert on.version_effective_date == date(2019, 4, 1) == after.version_effective_date
    assert on.next_version_date is None
    assert not on.text.startswith("OLD TEXT")


def test_evidence_describes_its_source(local: LocalRegulations) -> None:
    item = evidence(local, date(2020, 1, 1))
    assert item.reg_ref == "12 CFR 1005.11"
    assert item.origin == "local_snapshot"
    assert item.as_of == date(2020, 1, 1)
    assert item.locator == "regulations/reg-e/1005.11/2019-04-01.md"
    assert len(item.sha256) == 64
    assert item.text.startswith("# § 1005.11")
    assert "version_effective_date" not in item.text  # front matter is not regulation text
    assert item.source_url.startswith("https://www.ecfr.gov/")
    assert not hasattr(item, "doc_id")  # never a fabricated document citation


def test_snapshot_coverage_is_separate_from_version_effective_dates(
    local: LocalRegulations,
) -> None:
    item = evidence(local, date(2024, 6, 30))  # the snapshot day is still covered
    assert item.coverage_from == ECFR_HISTORY_START == date(2017, 1, 1)
    assert item.coverage_through == date(2024, 6, 30)
    assert item.next_version_date is None  # open version, but coverage still ends
    assert reason(local, date(2024, 7, 1)) is UnavailableReason.BEYOND_COVERAGE


def test_dates_before_the_history_start_are_never_answered_with_an_early_version(
    local: LocalRegulations,
) -> None:
    assert reason(local, date(2016, 12, 31)) is UnavailableReason.BEFORE_COVERAGE
    assert evidence(local, date(2017, 1, 1)).version_effective_date == date(2017, 1, 1)


def test_a_section_added_later_has_no_version_before_it(local: LocalRegulations) -> None:
    assert reason(local, date(2019, 12, 31), "1005.99") is UnavailableReason.NO_VERSION
    assert evidence(local, date(2020, 1, 1), "1005.99").version_effective_date == date(2020, 1, 1)


def test_an_unknown_section_is_reported(local: LocalRegulations) -> None:
    assert reason(local, date(2020, 1, 1), "1005.55") is UnavailableReason.SECTION_UNKNOWN


@pytest.mark.parametrize(
    ("regulation", "section"),
    [
        ("reg-q", "1005.11"),
        ("reg-e", "../../secrets"),
        ("reg-e", "1005.11/../x"),
        ("REG-E", "1005.11"),
        ("reg-e", ""),
    ],
)
def test_invalid_requests_are_refused(
    local: LocalRegulations, regulation: str, section: str
) -> None:
    assert reason(local, date(2020, 1, 1), section, regulation) is (
        UnavailableReason.INVALID_REQUEST
    )


def test_a_removed_flag_is_surfaced_not_hidden(tmp_path: Path) -> None:
    builder = Root(tmp_path)
    builder.version("reg-e", "1005.11", "2017-01-01", None, REG_E_TEXT, removed="True")
    item = LocalRegulations(builder.write()).lookup("reg-e", "1005.11", date(2020, 1, 1))
    assert isinstance(item, RegulationEvidence) and item.removed_flag is True


# --- integrity ---


def test_a_changed_file_is_refused_not_served(root: Path) -> None:
    target = root / "data" / "real" / "regulations" / "reg-e" / "1005.11" / "2019-04-01.md"
    target.write_bytes(target.read_bytes() + b"tampered\n")
    local = LocalRegulations(root)
    assert reason(local, date(2020, 1, 1)) is UnavailableReason.INTEGRITY
    # Other versions are unaffected.
    assert evidence(local, date(2018, 1, 1)).version_effective_date == date(2017, 1, 1)


def test_a_missing_file_is_an_integrity_failure(root: Path) -> None:
    (root / "data" / "real" / "regulations" / "reg-e" / "1005.11" / "2019-04-01.md").unlink()
    assert reason(LocalRegulations(root), date(2020, 1, 1)) is UnavailableReason.INTEGRITY


def test_index_entries_cannot_point_outside_the_regulations_folder(tmp_path: Path) -> None:
    root = standard_root(tmp_path)
    index = root / "data" / "real" / "regulations" / "versions_index.csv"
    text = index.read_text(encoding="utf-8").replace(
        "regulations/reg-e/1005.11/2019-04-01.md", "../../MANIFEST.json"
    )
    index.write_text(text, encoding="utf-8", newline="")
    with pytest.raises(RegulationSourceError):
        LocalRegulations(root)


def test_a_missing_index_or_manifest_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(RegulationSourceError):
        LocalRegulations(tmp_path)


# --- verified rule constants ---


def provider(root: Path) -> VerifiedRuleProvider:
    return VerifiedRuleProvider(LocalRegulations(root), verified=pins(root))


def test_constants_come_from_a_verified_version(root: Path) -> None:
    rules = provider(root).reg_e(date(2020, 1, 1))
    assert isinstance(rules, RegEPeriods)
    assert (
        rules.notice_window_days,
        rules.written_confirmation_business_days,
        rules.initial_business_days,
        rules.new_account_business_days,
        rules.extended_calendar_days,
        rules.special_extended_calendar_days,
        rules.new_account_window_days,
        rules.provisional_credit_notice_business_days,
        rules.report_results_business_days,
        rules.correction_business_days,
    ) == (60, 10, 10, 20, 45, 90, 30, 2, 3, 1)
    assert rules.provenance.version_effective_date == date(2019, 4, 1)
    assert rules.provenance.section == "1005.11"
    assert rules.provenance.sha256 == pins(root)[("reg-e", "1005.11")]["2019-04-01"]


def test_reg_z_constants(root: Path) -> None:
    rules = provider(root).reg_z(date(2020, 1, 1))
    assert isinstance(rules, RegZPeriods)
    assert (
        rules.notice_window_days,
        rules.acknowledgement_days,
        rules.resolution_cycles,
        rules.resolution_max_days,
    ) == (60, 30, 2, 90)


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (date(2016, 12, 31), RuleUnavailableReason.BEFORE_COVERAGE),
        (date(2024, 7, 1), RuleUnavailableReason.BEYOND_COVERAGE),
        (date(2031, 1, 1), RuleUnavailableReason.BEYOND_COVERAGE),
    ],
)
def test_today_s_rules_are_never_applied_to_unsupported_dates(
    root: Path, as_of: date, expected: RuleUnavailableReason
) -> None:
    result = provider(root).reg_e(as_of)
    assert result == RuleUnavailable(expected)


def test_a_version_that_is_not_pinned_is_not_trusted(root: Path) -> None:
    table = pins(root)
    del table[("reg-e", "1005.11")]["2019-04-01"]
    result = VerifiedRuleProvider(LocalRegulations(root), verified=table).reg_e(date(2020, 1, 1))
    assert result == RuleUnavailable(RuleUnavailableReason.UNVERIFIED_TEXT)


def test_text_without_the_expected_wording_is_not_trusted(tmp_path: Path) -> None:
    builder = Root(tmp_path)
    # The same section with a different investigation period.
    changed = REG_E_TEXT.replace("within 10 business days of receiving a notice", "within 5 days")
    builder.version("reg-e", "1005.11", "2017-01-01", None, changed)
    root = builder.write()
    result = provider(root).reg_e(date(2020, 1, 1))
    assert result == RuleUnavailable(RuleUnavailableReason.UNVERIFIED_TEXT)


def test_a_tampered_version_yields_no_constants(root: Path) -> None:
    table = pins(root)
    target = root / "data" / "real" / "regulations" / "reg-z" / "1026.13" / "2017-01-01.md"
    target.write_bytes(target.read_bytes() + b"x")
    result = VerifiedRuleProvider(LocalRegulations(root), verified=table).reg_z(date(2020, 1, 1))
    assert result == RuleUnavailable(RuleUnavailableReason.INTEGRITY)


def test_the_shipped_table_pins_every_version_of_the_two_rule_sections() -> None:
    assert {key: len(value) for key, value in VERIFIED_VERSIONS.items()} == {
        ("reg-e", "1005.11"): 6,
        ("reg-z", "1026.13"): 4,
    }
    for versions in VERIFIED_VERSIONS.values():
        assert all(len(digest) == 64 for digest in versions.values())
