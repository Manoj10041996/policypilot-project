"""Business days on the Federal Reserve calendar, as CPS-SOP-231 requires (Phase 5).

A business day is Monday to Friday, excluding days the Federal Reserve Banks are closed (the
``federal_reserve_closed`` column of the supplied calendar; a holiday that falls on a Saturday is
not observed on Friday by the Federal Reserve, so Friday stays a business day). The case
database's own ``holidays`` table is deliberately not used.

The trigger date is never counted: ``add_business_days(start, 3)`` is the third business day
*after* ``start``. Dates outside the years present in the file raise ``CalendarCoverageError``;
the module never assumes a weekday-only calendar for uncovered years.

12 CFR 1005.2(d) defines a business day by the days the institution's offices are open. This
calendar is the bank's procedure (CPS-SOP-231), not a verified record of those days, so results
are labelled bank-calendar results and do not by themselves decide Regulation E compliance.
"""

import csv
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

CALENDAR_RELATIVE_PATH: Final = Path("data") / "real" / "calendar" / "us_federal_holidays.csv"
MANIFEST_RELATIVE_PATH: Final = Path("data") / "real" / "MANIFEST.json"
_MANIFEST_KEY: Final = "calendar/us_federal_holidays.csv"
_SOP_CALENDAR: Final = "CPS-SOP-231: Monday-Friday excluding Federal Reserve Bank holidays"
BUSINESS_DAY_BASIS: Final = (
    f"bank calendar ({_SOP_CALENDAR}); not verified as the institution's operating calendar "
    "under 12 CFR 1005.2(d)"
)
VERIFIED_BUSINESS_DAY_BASIS: Final = f"verified operating calendar ({_SOP_CALENDAR})"


class CalendarCoverageError(ValueError):
    """A date lies outside the years covered by the loaded calendar."""


class CalendarIntegrityError(ValueError):
    """The calendar file does not match its checksum or is malformed."""


def _require_date(name: str, value: object) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(f"{name} must be a calendar date, not a datetime")
    return value


@dataclass(frozen=True, slots=True)
class FederalReserveCalendar:
    closed_days: frozenset[date]
    covered_from: date
    covered_through: date
    # True only when someone has verified that these are the days the institution's offices are
    # open (12 CFR 1005.2(d)). The loader never sets it.
    operating_calendar_verified: bool = False

    def __post_init__(self) -> None:
        if self.covered_from > self.covered_through:
            raise ValueError("covered_from must not be after covered_through")
        for day in self.closed_days:
            if not self.covered_from <= day <= self.covered_through:
                raise ValueError("a closed day lies outside the covered range")

    def covers(self, day: date) -> bool:
        return self.covered_from <= _require_date("day", day) <= self.covered_through

    def is_business_day(self, day: date) -> bool:
        self._require_covered(day)
        return day.weekday() < 5 and day not in self.closed_days

    def add_business_days(self, start: date, count: int) -> date:
        """The ``count``-th business day after ``start`` (``start`` itself is never counted)."""
        self._require_covered(start)
        if count < 1:
            raise ValueError("count must be at least 1")
        current = start
        remaining = count
        while remaining:
            current += timedelta(days=1)
            if self.is_business_day(current):
                remaining -= 1
        return current

    def business_days_between(self, start: date, end: date) -> int:
        """Business days in ``(start, end]``: ``end`` is counted, ``start`` is not."""
        self._require_covered(start)
        self._require_covered(end)
        if end < start:
            raise ValueError("end must not be before start")
        total = 0
        current = start
        while current < end:
            current += timedelta(days=1)
            if self.is_business_day(current):
                total += 1
        return total

    def _require_covered(self, day: date) -> None:
        if not self.covers(day):
            raise CalendarCoverageError(
                f"the calendar covers {self.covered_from} to {self.covered_through} only"
            )


def load_federal_reserve_calendar(reference_root: Path) -> FederalReserveCalendar:
    """Load the supplied calendar after checking its SHA-256 against ``MANIFEST.json``."""
    csv_path = reference_root / CALENDAR_RELATIVE_PATH
    if not csv_path.is_file():
        raise FileNotFoundError("federal holiday calendar file not found")
    content = csv_path.read_bytes()
    _verify_checksum(reference_root / MANIFEST_RELATIVE_PATH, content)
    closed: set[date] = set()
    years: set[int] = set()
    try:
        reader = csv.DictReader(content.decode("utf-8").splitlines())
        for row in reader:
            day = date.fromisoformat(row["date"])
            flag = row["federal_reserve_closed"]
            if flag not in {"True", "False"}:
                raise ValueError("unexpected closed flag")
            years.add(day.year)
            if flag == "True":
                closed.add(day)
    except (KeyError, ValueError, UnicodeDecodeError):
        raise CalendarIntegrityError("the federal holiday calendar is malformed") from None
    if not years:
        raise CalendarIntegrityError("the federal holiday calendar has no rows")
    return FederalReserveCalendar(
        closed_days=frozenset(closed),
        covered_from=date(min(years), 1, 1),
        covered_through=date(max(years), 12, 31),
    )


def _verify_checksum(manifest_path: Path, content: bytes) -> None:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries: Iterable[dict[str, str]] = manifest["files"]
        expected = next(e["sha256"] for e in entries if e["path"] == _MANIFEST_KEY)
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        raise CalendarIntegrityError("the calendar has no checksum in MANIFEST.json") from None
    if hashlib.sha256(content).hexdigest() != expected:
        raise CalendarIntegrityError("the calendar file does not match its recorded checksum")
