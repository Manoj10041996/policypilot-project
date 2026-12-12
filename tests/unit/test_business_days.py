"""Business-day arithmetic on the Federal Reserve calendar (CPS-SOP-231).

Expected dates are worked out by hand from a real calendar, not from the code under test:
2024-07-04 (Thursday) and 2024-06-19 (Wednesday) are Federal Reserve holidays; 2026-07-04 is a
Saturday holiday that the Federal Reserve does not observe on Friday 2026-07-03.
"""

import csv
import hashlib
import io
import json
from datetime import date
from pathlib import Path

import pytest

from app.tools.business_days import (
    CalendarCoverageError,
    CalendarIntegrityError,
    FederalReserveCalendar,
    load_federal_reserve_calendar,
)

CSV_HEADER = "date,name,observed,actual_date,weekday,federal_reserve_closed\n"
ROWS = [
    # date, name, observed, actual_date, weekday, closed
    ("2024-06-19", "Juneteenth", "False", "2024-06-19", "Wednesday", "True"),
    ("2024-07-04", "Independence Day", "False", "2024-07-04", "Thursday", "True"),
    ("2024-12-25", "Christmas Day", "False", "2024-12-25", "Wednesday", "True"),
    ("2025-01-01", "New Year's Day", "False", "2025-01-01", "Wednesday", "True"),
    ("2026-07-03", "Independence Day", "True", "2026-07-04", "Friday", "False"),
    ("2026-07-04", "Independence Day", "False", "2026-07-04", "Saturday", "False"),
    ("2026-11-26", "Thanksgiving Day", "False", "2026-11-26", "Thursday", "True"),
]
COVERED_FROM = date(2024, 1, 1)
COVERED_THROUGH = date(2026, 12, 31)


def write_reference(root: Path, rows: list[tuple[str, ...]] = ROWS) -> None:
    calendar_dir = root / "data" / "real" / "calendar"
    calendar_dir.mkdir(parents=True)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    for row in rows:
        writer.writerow(row)
    body = CSV_HEADER + buffer.getvalue()
    csv_path = calendar_dir / "us_federal_holidays.csv"
    csv_path.write_bytes(body.encode("utf-8"))
    manifest = {
        "files": [
            {
                "path": "calendar/us_federal_holidays.csv",
                "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            }
        ]
    }
    (root / "data" / "real" / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def calendar(tmp_path: Path) -> FederalReserveCalendar:
    write_reference(tmp_path)
    return load_federal_reserve_calendar(tmp_path)


def test_weekends_and_closed_days_are_not_business_days(calendar: FederalReserveCalendar) -> None:
    assert calendar.is_business_day(date(2024, 7, 3)) is True  # Wednesday
    assert calendar.is_business_day(date(2024, 7, 4)) is False  # holiday
    assert calendar.is_business_day(date(2024, 7, 6)) is False  # Saturday
    assert calendar.is_business_day(date(2024, 7, 7)) is False  # Sunday


def test_a_saturday_holiday_is_not_observed_on_friday(calendar: FederalReserveCalendar) -> None:
    assert calendar.is_business_day(date(2026, 7, 3)) is True
    assert calendar.add_business_days(date(2026, 7, 2), 1) == date(2026, 7, 3)


def test_counting_excludes_the_start_date_and_skips_holidays(
    calendar: FederalReserveCalendar,
) -> None:
    # Mon 2024-07-01 + 3: Tue 2 (1), Wed 3 (2), Thu 4 is a holiday, Fri 5 (3).
    assert calendar.add_business_days(date(2024, 7, 1), 3) == date(2024, 7, 5)
    assert calendar.add_business_days(date(2024, 7, 1), 1) == date(2024, 7, 2)


def test_a_non_business_start_date_is_never_counted(calendar: FederalReserveCalendar) -> None:
    # Saturday 2024-07-06: first business day after it is Monday 2024-07-08.
    assert calendar.add_business_days(date(2024, 7, 6), 1) == date(2024, 7, 8)
    # Holiday 2024-07-04 itself: Friday 07-05 is the first business day after.
    assert calendar.add_business_days(date(2024, 7, 4), 1) == date(2024, 7, 5)


def test_a_friday_start_rolls_over_the_weekend(calendar: FederalReserveCalendar) -> None:
    assert calendar.add_business_days(date(2024, 6, 28), 1) == date(2024, 7, 1)
    # Jul 1 (1), 2 (2), 3 (3), Jul 4 holiday, Jul 5 (4), Jul 8 (5).
    assert calendar.add_business_days(date(2024, 6, 28), 5) == date(2024, 7, 8)


def test_ten_business_days_across_a_holiday(calendar: FederalReserveCalendar) -> None:
    # Mon 2024-06-17: 18 (1), 19 holiday, 20 (2), 21 (3), 24 (4), 25 (5), 26 (6), 27 (7),
    # 28 (8), Jul 1 (9), Jul 2 (10).
    assert calendar.add_business_days(date(2024, 6, 17), 10) == date(2024, 7, 2)


def test_thanksgiving_is_skipped(calendar: FederalReserveCalendar) -> None:
    # Mon 2026-11-23: Tue 24 (1), Wed 25 (2), Thu 26 holiday, Fri 27 (3).
    assert calendar.add_business_days(date(2026, 11, 23), 3) == date(2026, 11, 27)


def test_year_end_crossing(calendar: FederalReserveCalendar) -> None:
    # Mon 2024-12-23: Tue 24 (1), Wed 25 holiday, Thu 26 (2), Fri 27 (3), Mon 30 (4),
    # Tue 31 (5), Wed Jan 1 holiday, Thu Jan 2 (6).
    assert calendar.add_business_days(date(2024, 12, 23), 6) == date(2025, 1, 2)


def test_business_days_between_counts_end_but_not_start(calendar: FederalReserveCalendar) -> None:
    assert calendar.business_days_between(date(2024, 7, 1), date(2024, 7, 5)) == 3
    assert calendar.business_days_between(date(2024, 7, 5), date(2024, 7, 5)) == 0
    assert calendar.business_days_between(date(2024, 7, 5), date(2024, 7, 8)) == 1


def test_business_days_between_rejects_a_reversed_range(calendar: FederalReserveCalendar) -> None:
    with pytest.raises(ValueError):
        calendar.business_days_between(date(2024, 7, 5), date(2024, 7, 1))


def test_zero_or_negative_counts_are_rejected(calendar: FederalReserveCalendar) -> None:
    for count in (0, -1):
        with pytest.raises(ValueError):
            calendar.add_business_days(date(2024, 7, 1), count)


def test_a_datetime_is_not_a_date(calendar: FederalReserveCalendar) -> None:
    from datetime import datetime

    with pytest.raises(TypeError):
        calendar.is_business_day(datetime(2024, 7, 1))  # type: ignore[arg-type]


# --- coverage: never guess outside the loaded calendar ---


def test_dates_outside_coverage_are_an_error_not_a_guess(
    calendar: FederalReserveCalendar,
) -> None:
    with pytest.raises(CalendarCoverageError):
        calendar.is_business_day(date(2023, 12, 29))
    with pytest.raises(CalendarCoverageError):
        calendar.is_business_day(date(2027, 1, 4))


def test_a_count_that_runs_past_coverage_is_an_error(calendar: FederalReserveCalendar) -> None:
    with pytest.raises(CalendarCoverageError):
        calendar.add_business_days(date(2026, 12, 29), 5)
    # Exactly reaching the last covered day is fine: Dec 29 (Tue) + 2 = Thu Dec 31.
    assert calendar.add_business_days(date(2026, 12, 29), 2) == date(2026, 12, 31)


def test_start_before_coverage_is_an_error(calendar: FederalReserveCalendar) -> None:
    with pytest.raises(CalendarCoverageError):
        calendar.add_business_days(date(2023, 12, 29), 1)


def test_coverage_is_whole_calendar_years_present_in_the_file(tmp_path: Path) -> None:
    write_reference(tmp_path)
    loaded = load_federal_reserve_calendar(tmp_path)
    assert loaded.covered_from == date(2024, 1, 1)
    assert loaded.covered_through == date(2026, 12, 31)


# --- integrity ---


def test_a_modified_calendar_file_is_rejected(tmp_path: Path) -> None:
    write_reference(tmp_path)
    csv_path = tmp_path / "data" / "real" / "calendar" / "us_federal_holidays.csv"
    csv_path.write_bytes(
        csv_path.read_bytes() + b"2024-08-01,Fake,False,2024-08-01,Thursday,True\n"
    )
    with pytest.raises(CalendarIntegrityError):
        load_federal_reserve_calendar(tmp_path)


def test_a_calendar_missing_from_the_manifest_is_rejected(tmp_path: Path) -> None:
    write_reference(tmp_path)
    (tmp_path / "data" / "real" / "MANIFEST.json").write_text('{"files": []}', encoding="utf-8")
    with pytest.raises(CalendarIntegrityError):
        load_federal_reserve_calendar(tmp_path)


def test_a_missing_calendar_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_federal_reserve_calendar(tmp_path)


def test_a_malformed_row_is_rejected(tmp_path: Path) -> None:
    write_reference(tmp_path, [("not-a-date", "X", "False", "2024-01-01", "Monday", "True")])
    with pytest.raises(CalendarIntegrityError):
        load_federal_reserve_calendar(tmp_path)


def test_direct_construction_validates_the_coverage() -> None:
    with pytest.raises(ValueError):
        FederalReserveCalendar(
            closed_days=frozenset(),
            covered_from=date(2025, 1, 1),
            covered_through=date(2024, 1, 1),
        )
    with pytest.raises(ValueError):
        FederalReserveCalendar(
            closed_days=frozenset({date(2023, 1, 2)}),
            covered_from=date(2024, 1, 1),
            covered_through=date(2024, 12, 31),
        )


def test_the_supplied_calendar_is_not_a_verified_operating_calendar(
    calendar: FederalReserveCalendar,
) -> None:
    assert calendar.operating_calendar_verified is False
